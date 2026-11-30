// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use std::sync::Arc;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use prost::Message as _;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::cast::test_cast_conformance;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::compute::conformance::hegel::draw_validity_for;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;
use vortex_zigzag::ZigZagArraySlotsExt;
use vortex_zigzag::ZigZagSlots;
use vortex_zigzag::zigzag_encode;

use crate::Pivco;
use crate::PivcoArrayExt;
use crate::PivcoData;
use crate::PivcoMetadata;
use crate::PivcoOptions;
use crate::PivcoPlugin;
use crate::PivcoTreeMode;
use crate::bitmap_rans::BM_MARKER_ALL_ONE;
use crate::bitmap_rans::BM_MARKER_ALL_ZERO;
use crate::bitmap_rans::BM_MARKER_RAW;
use crate::bitmap_rans::BM_MARKER_SPARSE_ONE;
use crate::bitmap_rans::BM_MARKER_SPARSE_ZERO;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::codec::DecodeWorkspace;
use crate::codec::PivcoBlockOffset;
use crate::codec::estimate_compressed_bits;
use crate::compute::PivcoZigZagKernel;
use crate::pow2_bin::MAX_SYMS;
use crate::pow2_bin::encode_pow2_bin;
use crate::pow2_bin::sym_max_value;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_cst_scalar;
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_cst_vec_scalar;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_cst_scalar;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::merge_vec_vec_scalar;
use crate::simd::pack_64_bytes01;
use crate::simd::pack_64_bytes01_scalar;
use crate::simd::pack_flat_codes;
use crate::simd::pack_flat_codes_scalar;
use crate::simd::partition_ranks_by_pivot;
use crate::simd::partition_ranks_scalar;
use crate::simd::popcount_bits;
use crate::simd::popcount_bits_scalar;
use crate::simd::unpack_flat_codes;
use crate::simd::unpack_flat_codes_scalar;
use crate::tree::EMPTY_TREE_BYTES;
use crate::tree::PivcoTree;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    vortex_zigzag::initialize(&session);
    crate::initialize(&session);
    session
});

fn draw_pivco_options(tc: &TestCase) -> PivcoOptions {
    let (tree_mode, pha_enabled) = match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => (PivcoTreeMode::Huffman, false),
        1 => (PivcoTreeMode::Huffman, true),
        _ => (PivcoTreeMode::OrderPreserving, true),
    };
    let allow_flat = tc.draw(gs::booleans());
    let block_shift = tc.draw(gs::integers::<u8>().min_value(10).max_value(13));
    PivcoOptions {
        tree_mode,
        pha_enabled,
        allow_flat,
        block_shift,
    }
}

fn draw_u64_values(tc: &TestCase, len: usize, max_val: u64) -> Vec<u64> {
    if len == 0 {
        return Vec::new();
    }
    match tc.draw(gs::integers::<u8>().max_value(5)) {
        // Constant column.
        0 => {
            let v = tc.draw(gs::integers::<u64>().max_value(max_val));
            vec![v; len]
        }
        // Two-symbol skewed column (triggers ALL_ZERO / ALL_ONE / SPARSE / rANS).
        1 => {
            let a = tc.draw(gs::integers::<u64>().max_value(max_val));
            let b = tc.draw(gs::integers::<u64>().max_value(max_val));
            let pct = tc.draw(gs::integers::<u8>().min_value(1).max_value(50));
            let seed = tc.draw(gs::integers::<u64>());
            let mut rng = StdRng::seed_from_u64(seed);
            (0..len)
                .map(|_| {
                    if rng.random_range(0..100u8) < pct {
                        b
                    } else {
                        a
                    }
                })
                .collect()
        }
        // Small inline symbols (`< 32`, `!has_extra_bits`).
        2 => {
            let hi = max_val.min(31);
            let seed = tc.draw(gs::integers::<u64>());
            let mut rng = StdRng::seed_from_u64(seed);
            (0..len).map(|_| rng.random_range(0..=hi)).collect()
        }
        // Heavy-tailed / wide `ebits` mix (including `ebits > 57` when `max_val` allows).
        3 => {
            let seed = tc.draw(gs::integers::<u64>());
            let mut rng = StdRng::seed_from_u64(seed);
            (0..len)
                .map(|_| {
                    let bucket = rng.random_range(0..100u8);
                    if bucket < 70 {
                        rng.random_range(0..=max_val.min(7))
                    } else if bucket < 90 {
                        rng.random_range(0..=max_val.min(4_096))
                    } else {
                        rng.random_range(0..=max_val)
                    }
                })
                .collect()
        }
        // Boundary extremes (0, 31, 32, max_val, etc.).
        4 => {
            let candidates: Vec<u64> = [
                0,
                1,
                31,
                32,
                33,
                63,
                64,
                255,
                1 << 20,
                1 << 57,
                max_val.saturating_sub(1),
                max_val,
            ]
            .into_iter()
            .filter(|&v| v <= max_val)
            .collect();
            let seed = tc.draw(gs::integers::<u64>());
            let mut rng = StdRng::seed_from_u64(seed);
            (0..len)
                .map(|_| candidates[rng.random_range(0..candidates.len())])
                .collect()
        }
        // Direct small-length arbitrary draw for shrinking.
        _ => {
            let seed = tc.draw(gs::integers::<u64>());
            let mut rng = StdRng::seed_from_u64(seed);
            (0..len).map(|_| rng.random_range(0..=max_val)).collect()
        }
    }
}

fn draw_nonneg_primitive(tc: &TestCase, len: usize) -> PrimitiveArray {
    let ptype = match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => PType::U8,
        1 => PType::U16,
        2 => PType::U32,
        3 => PType::U64,
        4 => PType::I8,
        5 => PType::I16,
        6 => PType::I32,
        _ => PType::I64,
    };
    let nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let validity = draw_validity_for(tc, nullability, len);
    let max_val = match ptype {
        PType::U8 => u64::from(u8::MAX),
        PType::U16 => u64::from(u16::MAX),
        PType::U32 => u64::from(u32::MAX),
        PType::U64 => u64::MAX,
        PType::I8 => i8::MAX as u64,
        PType::I16 => i16::MAX as u64,
        PType::I32 => i32::MAX as u64,
        PType::I64 => i64::MAX as u64,
        _ => unreachable!(),
    };
    let vals = draw_u64_values(tc, len, max_val);
    // Inject negative garbage into null slots of signed arrays to verify encoder ignores null lanes.
    let inject_neg_nulls = ptype.is_signed_int() && matches!(validity, Validity::Array(_));
    let valid_mask = inject_neg_nulls.then(|| {
        let mut ctx = SESSION.create_execution_ctx();
        validity
            .execute_mask(len, &mut ctx)
            .vortex_expect("validity mask")
    });

    match ptype {
        PType::U8 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().map(|v| v as u8)),
            validity,
        ),
        PType::U16 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().map(|v| v as u16)),
            validity,
        ),
        PType::U32 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().map(|v| v as u32)),
            validity,
        ),
        PType::U64 => PrimitiveArray::new(Buffer::from_iter(vals), validity),
        PType::I8 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().enumerate().map(|(i, v)| {
                if valid_mask.as_ref().is_some_and(|m| !m.value(i)) {
                    i8::MIN
                } else {
                    v as i8
                }
            })),
            validity,
        ),
        PType::I16 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().enumerate().map(|(i, v)| {
                if valid_mask.as_ref().is_some_and(|m| !m.value(i)) {
                    i16::MIN
                } else {
                    v as i16
                }
            })),
            validity,
        ),
        PType::I32 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().enumerate().map(|(i, v)| {
                if valid_mask.as_ref().is_some_and(|m| !m.value(i)) {
                    i32::MIN
                } else {
                    v as i32
                }
            })),
            validity,
        ),
        PType::I64 => PrimitiveArray::new(
            Buffer::from_iter(vals.into_iter().enumerate().map(|(i, v)| {
                if valid_mask.as_ref().is_some_and(|m| !m.value(i)) {
                    i64::MIN
                } else {
                    v as i64
                }
            })),
            validity,
        ),
        _ => unreachable!(),
    }
}

fn make_wide_ebits_u64(len: usize, seed: u64) -> PrimitiveArray {
    let mut rng = StdRng::seed_from_u64(seed);
    let vals: Vec<u64> = (0..len)
        .map(|i| match i % 5 {
            0 => rng.random_range(0..32u64),
            1 => 32 + rng.random_range(0..2_048u64),
            2 => (1u64 << 30) + rng.random_range(0..100_000u64),
            3 => (1u64 << 58) + rng.random_range(0..(1u64 << 57)),
            _ => u64::MAX - rng.random_range(0..1_000u64),
        })
        .collect();
    PrimitiveArray::new(Buffer::from_iter(vals), Validity::NonNullable)
}

#[hegel::test(test_cases = 100, print_blob = true)]
fn hegel_pivco_roundtrip_and_ops(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let opts = draw_pivco_options(&tc);
    let len = match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => 0,
        1 => tc.draw(gs::integers::<usize>().min_value(1).max_value(128)),
        2 => tc.draw(gs::integers::<usize>().min_value(129).max_value(1_050)),
        _ => tc.draw(gs::integers::<usize>().min_value(1_051).max_value(2_500)),
    };
    let prim = draw_nonneg_primitive(&tc, len);
    let encoded = Pivco::encode_with_options(&prim, opts, &mut ctx)
        .vortex_expect("encode non-negative primitive")
        .into_array();

    check_encoding_roundtrip_and_ops(
        &tc,
        &encoded,
        &prim.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
    .vortex_expect("pivco roundtrip and ops");
}

#[hegel::test(test_cases = 100, print_blob = true)]
fn hegel_pivco_wire_fuzz_deserialize_and_execute(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let opts = draw_pivco_options(&tc);
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(1_200));
    let prim = draw_nonneg_primitive(&tc, len);
    let encoded = Pivco::encode_with_options(&prim, opts, &mut ctx)
        .vortex_expect("encode")
        .into_array();
    let ser = PivcoPlugin
        .serialize(&encoded, &SESSION)
        .vortex_expect("serialize")
        .vortex_expect("some");

    let mut meta_bytes = ser.metadata;
    let mut raw_bufs: Vec<Vec<u8>> = ser.buffers.into_iter().map(|b| b.to_vec()).collect();
    let children = ser.children;

    // Apply 1..=4 arbitrary mutations across metadata and the 3 payload buffers.
    let num_mutations = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
    for _ in 0..num_mutations {
        let target_idx = tc.draw(gs::integers::<usize>().max_value(3));
        let target = if target_idx == 0 {
            &mut meta_bytes
        } else {
            &mut raw_bufs[target_idx - 1]
        };
        match tc.draw(gs::integers::<u8>().max_value(2)) {
            0 if !target.is_empty() => {
                let pos = tc.draw(gs::integers::<usize>().max_value(target.len() - 1));
                let val = tc.draw(gs::integers::<u8>());
                target[pos] = val;
            }
            1 if !target.is_empty() => {
                let new_len = tc.draw(gs::integers::<usize>().max_value(target.len() - 1));
                target.truncate(new_len);
            }
            _ => {
                let extra: Vec<u8> = tc.draw(gs::vecs(gs::integers::<u8>()).max_size(16));
                target.extend_from_slice(&extra);
            }
        }
    }

    let aligns = [
        Alignment::of::<u32>(),
        Alignment::of::<u32>(),
        Alignment::of::<u64>(),
    ];
    let handles: Vec<BufferHandle> = raw_bufs
        .into_iter()
        .zip(aligns)
        .map(|(v, align)| BufferHandle::new_host(ByteBuffer::copy_from_aligned(v, align)))
        .collect();

    if let Ok(deser) = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            encoded.dtype(),
            encoded.len(),
            &meta_bytes,
            &handles,
            &children,
        ),
        &SESSION,
    ) {
        drop(deser.clone().execute::<PrimitiveArray>(&mut ctx));
        if !deser.is_empty() {
            drop(deser.execute_scalar(0, &mut ctx));
            drop(deser.execute_scalar(deser.len() - 1, &mut ctx));
        }
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_pivco_metadata_golden() {
    check_metadata(
        "pivco.metadata",
        &PivcoMetadata {
            offset: 7,
            last_block_len: 1024,
            block_shift: 12,
            tree_bytes: vec![1, 0, 0, 0, 1],
            has_validity: true,
        }
        .encode_to_vec(),
    );
}

#[test]
fn test_trailing_extra_children_ignored() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let vals: Vec<u32> = (0..128u32).map(|i| i % 7).collect();

    // Case 1: Nullable AllValid (`has_validity == false`), with a trailing all-false bool child.
    let all_valid_prim = PrimitiveArray::new(Buffer::from_iter(vals.clone()), Validity::AllValid);
    let enc_all_valid =
        Pivco::encode_with_options(&all_valid_prim, PivcoOptions::pha(), &mut ctx)?.into_array();
    let ser1 = PivcoPlugin
        .serialize(&enc_all_valid, &SESSION)?
        .vortex_expect("serialize");
    let meta1 = PivcoMetadata::decode(ser1.metadata.as_slice())?;
    assert!(!meta1.has_validity);
    assert!(ser1.children.is_empty());
    let bufs1: Vec<BufferHandle> = ser1
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    let bogus_trailing = ConstantArray::new(false, all_valid_prim.len()).into_array();
    let deser1 = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            enc_all_valid.dtype(),
            enc_all_valid.len(),
            &ser1.metadata,
            &bufs1,
            &std::slice::from_ref(&bogus_trailing),
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(deser1, all_valid_prim.into_array(), &mut ctx);

    // Case 2: Nullable with bitmap validity (`has_validity == true`), plus a trailing extra child.
    let validity = Validity::from_iter((0..128).map(|i| i % 3 != 0));
    let nullable_prim = PrimitiveArray::new(Buffer::from_iter(vals), validity);
    let enc_nullable =
        Pivco::encode_with_options(&nullable_prim, PivcoOptions::pha(), &mut ctx)?.into_array();
    let ser2 = PivcoPlugin
        .serialize(&enc_nullable, &SESSION)?
        .vortex_expect("serialize");
    let meta2 = PivcoMetadata::decode(ser2.metadata.as_slice())?;
    assert!(meta2.has_validity);
    assert_eq!(ser2.children.len(), 1);
    let bufs2: Vec<BufferHandle> = ser2
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    let mut children2 = ser2.children;
    children2.push(bogus_trailing);
    let deser2 = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            enc_nullable.dtype(),
            enc_nullable.len(),
            &ser2.metadata,
            &bufs2,
            &children2,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(deser2, nullable_prim.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_empty_canonical_wire_form() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let empty_prim = PrimitiveArray::new(Buffer::<u32>::empty(), Validity::NonNullable);
    let enc = Pivco::encode_with_options(&empty_prim, PivcoOptions::pha(), &mut ctx)?.into_array();
    let ser = PivcoPlugin
        .serialize(&enc, &SESSION)?
        .vortex_expect("serialize");
    let meta = PivcoMetadata::decode(ser.metadata.as_slice())?;
    assert_eq!(
        meta.block_shift,
        u32::from(crate::codec::DEFAULT_BLOCK_SHIFT)
    );
    assert_eq!(meta.tree_bytes, EMPTY_TREE_BYTES);

    // Encoding an empty array with non-default block_shift still serializes to canonical shift 12.
    for shift in [10u8, 13] {
        let shifted = Pivco::encode_with_options(
            &empty_prim,
            PivcoOptions::pha().with_block_shift(shift),
            &mut ctx,
        )?
        .into_array();
        let ser_shifted = PivcoPlugin
            .serialize(&shifted, &SESSION)?
            .vortex_expect("serialize shifted empty");
        assert_eq!(ser_shifted.metadata, ser.metadata);
    }

    let bufs: Vec<BufferHandle> = ser
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    let deser = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            enc.dtype(),
            0,
            &ser.metadata,
            &bufs,
            &ser.children,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(deser, empty_prim.into_array(), &mut ctx);

    // Empty slice of a multi-symbol array also serializes to canonical `[TAG_LEAF, 0]`.
    let non_empty = PrimitiveArray::from_iter((0..128u32).map(|i| i % 5));
    let enc_non_empty = Pivco::encode(&non_empty, &mut ctx)?;
    let empty_sliced_data = enc_non_empty.data().slice(non_empty.len(), 10..10)?;
    let empty_sliced = Pivco::try_new(
        non_empty.dtype().clone(),
        0,
        empty_sliced_data,
        Validity::NonNullable,
    )?
    .into_array();
    let ser_slice = PivcoPlugin
        .serialize(&empty_sliced, &SESSION)?
        .vortex_expect("serialize empty slice");
    let slice_meta = PivcoMetadata::decode(ser_slice.metadata.as_slice())?;
    assert_eq!(slice_meta.tree_bytes, EMPTY_TREE_BYTES);

    // Reject non-canonical `len == 0` wire forms (`[]`, `[TAG_LEAF, 1]`, multi-symbol tree)
    // and non-canonical `block_shift != 12`.
    for bad_shift in [10u32, 11, 13] {
        let bad_meta = PivcoMetadata {
            block_shift: bad_shift,
            ..meta.clone()
        };
        assert!(
            PivcoPlugin
                .deserialize(
                    ArrayDeserialization::new(
                        crate::pivco_id(),
                        enc.dtype(),
                        0,
                        &bad_meta.encode_to_vec(),
                        &bufs,
                        &[],
                    ),
                    &SESSION,
                )
                .is_err(),
            "expected empty PivcoArray with block_shift={bad_shift} to be rejected"
        );
    }
    for bad_tree in [vec![], vec![0, 1], vec![1, 0, 0, 0, 1]] {
        let bad_meta = PivcoMetadata {
            tree_bytes: bad_tree,
            ..meta.clone()
        };
        assert!(
            PivcoPlugin
                .deserialize(
                    ArrayDeserialization::new(
                        crate::pivco_id(),
                        enc.dtype(),
                        0,
                        &bad_meta.encode_to_vec(),
                        &bufs,
                        &[],
                    ),
                    &SESSION,
                )
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn test_sliced_serialize_trims_and_rebases() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = make_wide_ebits_u64(3_500, 42);
    let enc =
        Pivco::encode_with_options(&prim, PivcoOptions::pha().with_block_shift(10), &mut ctx)?;
    let full_tree_len = enc.data().tree_payload().len();
    let full_raw_len = enc.data().raw_bits().len();

    // Slice into blocks 1..3: `slice` is metadata-only (keeps payload handles untrimmed),
    // and `serialize` trims and rebases `hdr[0]` to zero.
    let range = 1_100..2_600;
    let sliced_data = enc.data().slice(prim.len(), range.clone())?;
    assert_eq!(sliced_data.tree_payload().len(), full_tree_len);
    assert_eq!(sliced_data.raw_bits().len(), full_raw_len);
    let sliced = Pivco::try_new(
        prim.dtype().clone(),
        range.len(),
        sliced_data,
        Validity::NonNullable,
    )?
    .into_array();

    let ser = PivcoPlugin
        .serialize(&sliced, &SESSION)?
        .vortex_expect("serialize sliced");
    let bufs: Vec<BufferHandle> = ser
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    assert!(bufs[1].len() < full_tree_len);
    assert!(bufs[2].len() < full_raw_len);
    let first_hdr = PivcoBlockOffset::read_at(bufs[0].as_host().as_ref(), 0, true);
    assert_eq!(first_hdr.tree_byte_offset, 0);
    assert_eq!(first_hdr.raw_word_offset, 0);

    let deser = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            sliced.dtype(),
            sliced.len(),
            &ser.metadata,
            &bufs,
            &ser.children,
        ),
        &SESSION,
    )?;
    let expected = prim.into_array().slice(range)?;
    assert_arrays_eq!(deser, expected, &mut ctx);
    Ok(())
}

#[test]
fn test_rejects_corrupt_metadata_and_headers() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arr = make_wide_ebits_u64(2_500, 909);
    let pivco =
        Pivco::encode_with_options(&arr, PivcoOptions::pha().with_block_shift(10), &mut ctx)?
            .into_array();
    let ser = PivcoPlugin
        .serialize(&pivco, &SESSION)?
        .vortex_expect("ser");
    let base_meta = PivcoMetadata::decode(ser.metadata.as_slice())?;
    let base_bufs: Vec<BufferHandle> = ser
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();

    let make_unaligned = |src: &BufferHandle| -> BufferHandle {
        let host = src.as_host();
        let mut tmp = ByteBufferMut::with_capacity_aligned(host.len() + 1, Alignment::of::<u8>());
        tmp.push(0u8);
        tmp.extend_from_slice(host.as_ref());
        BufferHandle::new_host(tmp.freeze().slice_unaligned(1..))
    };

    #[derive(Clone, Copy, Debug)]
    enum Case {
        TooFewBuffers,
        TooManyBuffers,
        NonNullableWithDeclaredValidity,
        MissingDeclaredValidity,
        OffsetPlusLenOverflow,
        MisalignedRawBits,
        MisalignedTreePayload,
        TruncatedTreePayload,
        TruncatedRawBits,
        NonMonotonicRawHeader,
        UnalignedTreeHeader,
        LastBlockLenTooSmall,
        LastBlockLenZero,
        BlockShiftZero,
        NonEmptyRawWithoutExtraBits,
    }

    for case in [
        Case::TooFewBuffers,
        Case::TooManyBuffers,
        Case::NonNullableWithDeclaredValidity,
        Case::MissingDeclaredValidity,
        Case::OffsetPlusLenOverflow,
        Case::MisalignedRawBits,
        Case::MisalignedTreePayload,
        Case::TruncatedTreePayload,
        Case::TruncatedRawBits,
        Case::NonMonotonicRawHeader,
        Case::UnalignedTreeHeader,
        Case::LastBlockLenTooSmall,
        Case::LastBlockLenZero,
        Case::BlockShiftZero,
        Case::NonEmptyRawWithoutExtraBits,
    ] {
        let mut meta = base_meta.clone();
        let mut bufs = base_bufs.clone();
        let mut children = ser.children.clone();
        let mut dtype = pivco.dtype().clone();
        let mut len = pivco.len();

        match case {
            Case::TooFewBuffers => {
                bufs.pop();
            }
            Case::TooManyBuffers => {
                bufs.push(bufs[2].clone());
            }
            Case::NonNullableWithDeclaredValidity => {
                meta.has_validity = true;
                children.push(ConstantArray::new(true, len).into_array());
            }
            Case::MissingDeclaredValidity => {
                dtype = dtype.as_nullable();
                meta.has_validity = true;
                children.clear();
            }
            Case::OffsetPlusLenOverflow => {
                meta.offset = 1;
                len = usize::MAX;
            }
            Case::MisalignedRawBits => {
                bufs[2] = make_unaligned(&bufs[2]);
            }
            Case::MisalignedTreePayload => {
                bufs[1] = make_unaligned(&bufs[1]);
            }
            Case::TruncatedTreePayload => {
                bufs[1] = BufferHandle::new_host(
                    bufs[1]
                        .as_host()
                        .slice_with_alignment(0..bufs[1].len() - 4, Alignment::of::<u32>()),
                );
            }
            Case::TruncatedRawBits => {
                bufs[2] = BufferHandle::new_host(
                    bufs[2]
                        .as_host()
                        .slice_with_alignment(0..bufs[2].len() - 8, Alignment::of::<u64>()),
                );
            }
            Case::NonMonotonicRawHeader => {
                let mut h =
                    ByteBufferMut::with_capacity_aligned(bufs[0].len(), Alignment::of::<u32>());
                h.extend_from_slice(bufs[0].as_host().as_ref());
                h[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
                bufs[0] = BufferHandle::new_host(h.freeze());
            }
            Case::UnalignedTreeHeader => {
                let mut h =
                    ByteBufferMut::with_capacity_aligned(bufs[0].len(), Alignment::of::<u32>());
                h.extend_from_slice(bufs[0].as_host().as_ref());
                let b1 = u32::from_le_bytes([h[8], h[9], h[10], h[11]]);
                h[8..12].copy_from_slice(&(b1 + 1).to_le_bytes());
                bufs[0] = BufferHandle::new_host(h.freeze());
            }
            Case::LastBlockLenTooSmall => meta.last_block_len -= 1,
            Case::LastBlockLenZero => meta.last_block_len = 0,
            Case::BlockShiftZero => meta.block_shift = 0,
            Case::NonEmptyRawWithoutExtraBits => {
                let small_arr = PrimitiveArray::from_iter((0..1_200u32).map(|i| i % 5));
                let small_pivco = Pivco::encode_with_options(
                    &small_arr,
                    PivcoOptions::ph().with_block_shift(10),
                    &mut ctx,
                )?
                .into_array();
                let s_ser = PivcoPlugin
                    .serialize(&small_pivco, &SESSION)?
                    .vortex_expect("ser");
                meta = PivcoMetadata::decode(s_ser.metadata.as_slice())?;
                bufs = s_ser
                    .buffers
                    .into_iter()
                    .map(BufferHandle::new_host)
                    .collect();
                bufs[2] = BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                    [0u8; 8],
                    Alignment::of::<u64>(),
                ));
                children = s_ser.children;
                dtype = small_pivco.dtype().clone();
                len = small_pivco.len();
            }
        }

        assert!(
            PivcoPlugin
                .deserialize(
                    ArrayDeserialization::new(
                        ser.serialized_id,
                        &dtype,
                        len,
                        &meta.encode_to_vec(),
                        &bufs,
                        &children,
                    ),
                    &SESSION,
                )
                .is_err(),
            "expected error for corruption case {case:?}"
        );
    }
    Ok(())
}

#[test]
fn test_rejects_tree_symbols_exceeding_dtype_width() -> VortexResult<()> {
    let cases = [
        (PType::I8, 36u8, false),
        (PType::I8, 35, true),
        (PType::U8, 38, false),
        (PType::U8, 37, true),
        (PType::I16, 52, false),
        (PType::I16, 51, true),
        (PType::U16, 54, false),
        (PType::U16, 53, true),
        (PType::I32, 84, false),
        (PType::I32, 83, true),
        (PType::U32, 86, false),
        (PType::U32, 85, true),
        (PType::I64, 148, false),
        (PType::I64, 147, true),
        (PType::U64, 149, true),
    ];

    for (ptype, sym, should_accept) in cases {
        let tree = PivcoTree::single_symbol(sym);
        let has_extra = sym >= 32;
        let mut hdr = ByteBufferMut::with_capacity_aligned(16, Alignment::of::<u32>());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        if has_extra {
            hdr.extend_from_slice(&0u32.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes());
        if has_extra {
            hdr.extend_from_slice(&1u32.to_le_bytes());
        }
        let raw = if has_extra {
            ByteBuffer::copy_from_aligned([0u8; 8], Alignment::of::<u64>())
        } else {
            ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u64>()).freeze()
        };
        let meta = PivcoMetadata {
            offset: 0,
            last_block_len: 1,
            block_shift: 10,
            tree_bytes: tree.to_bytes(),
            has_validity: false,
        };
        let bufs = [
            BufferHandle::new_host(hdr.freeze()),
            BufferHandle::new_host(
                ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze(),
            ),
            BufferHandle::new_host(raw),
        ];
        let dtype = DType::Primitive(ptype, Nullability::NonNullable);
        let res = PivcoPlugin.deserialize(
            ArrayDeserialization::new(
                crate::pivco_id(),
                &dtype,
                1,
                &meta.encode_to_vec(),
                &bufs,
                &[],
            ),
            &SESSION,
        );
        assert_eq!(
            res.is_ok(),
            should_accept,
            "ptype={ptype:?}, sym={sym}, expected accept={should_accept}"
        );
    }
    Ok(())
}

#[test]
fn test_rejects_corrupt_sparse_rans_and_truncated_raw_bits() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut vals = vec![0u32; 2_048];
    for idx in [11, 513, 1_024, 1_900] {
        vals[idx] = 1;
    }
    let prim = PrimitiveArray::new(Buffer::from_iter(vals), Validity::NonNullable);
    let enc =
        Pivco::encode_with_options(&prim, PivcoOptions::pha().with_block_shift(11), &mut ctx)?
            .into_array();
    let ser = PivcoPlugin
        .serialize(&enc, &SESSION)?
        .vortex_expect("serialize");

    // Corrupt sparse index to out-of-bounds (>= block_len).
    let mut bad_payload = ser.buffers[1].to_vec();
    assert!(matches!(
        bad_payload[0],
        BM_MARKER_SPARSE_ONE | BM_MARKER_SPARSE_ZERO
    ));
    let oob_idx = 2_048u16.to_le_bytes();
    bad_payload[4..6].copy_from_slice(&oob_idx);
    let bufs = [
        BufferHandle::new_host(ser.buffers[0].clone()),
        BufferHandle::new_host(ByteBuffer::copy_from_aligned(
            bad_payload,
            Alignment::of::<u32>(),
        )),
        BufferHandle::new_host(ser.buffers[2].clone()),
    ];
    let deser = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            enc.dtype(),
            enc.len(),
            &ser.metadata,
            &bufs,
            &ser.children,
        ),
        &SESSION,
    )?;
    assert!(deser.execute::<PrimitiveArray>(&mut ctx).is_err());

    // Corrupt rANS payload: flip bytes inside a STATIC_BYTE_RANS block.
    let mut rng = StdRng::seed_from_u64(0x91A5_0001);
    let rans_vals: Vec<u32> = (0..4_096)
        .map(|_| u32::from(rng.random_range(0..100u32) < 10))
        .collect();
    let rans_prim = PrimitiveArray::new(Buffer::from_iter(rans_vals), Validity::NonNullable);
    let rans_enc =
        Pivco::encode_with_options(&rans_prim, PivcoOptions::pha(), &mut ctx)?.into_array();
    let rser = PivcoPlugin
        .serialize(&rans_enc, &SESSION)?
        .vortex_expect("serialize rans");
    let mut bad_rans = rser.buffers[1].to_vec();
    // Zero out initial rANS state words (invalid state < RANS_L).
    for b in &mut bad_rans[4..132] {
        *b = 0;
    }
    let rbufs = [
        BufferHandle::new_host(rser.buffers[0].clone()),
        BufferHandle::new_host(ByteBuffer::copy_from_aligned(
            bad_rans,
            Alignment::of::<u32>(),
        )),
        BufferHandle::new_host(rser.buffers[2].clone()),
    ];
    let rdeser = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            rans_enc.dtype(),
            rans_enc.len(),
            &rser.metadata,
            &rbufs,
            &rser.children,
        ),
        &SESSION,
    )?;
    assert!(rdeser.execute::<PrimitiveArray>(&mut ctx).is_err());
    Ok(())
}

#[test]
fn test_three_buffer_layout_and_zero_slack_tail_extra_bits() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // !has_extra_bits: raw_bits must be empty and stride == 4.
    let small = PrimitiveArray::from_iter((0..2_500u32).map(|i| i % 16));
    let enc_small =
        Pivco::encode_with_options(&small, PivcoOptions::pha().with_block_shift(10), &mut ctx)?;
    assert!(!enc_small.has_extra_bits());
    assert!(enc_small.raw_bits().is_empty());
    assert_eq!(enc_small.block_headers().len(), (3 + 1) * 4);
    assert_arrays_eq!(enc_small.into_array(), small.into_array(), &mut ctx);

    // has_extra_bits with ebits > 57 and exact-tail zero-slack `raw_bits`.
    let wide_vals: Vec<u64> = (0..1_025u64)
        .map(|i| {
            if i % 2 == 0 {
                u64::MAX - i
            } else {
                (1u64 << 62) + i
            }
        })
        .collect();
    let wide = PrimitiveArray::new(Buffer::from_iter(wide_vals), Validity::NonNullable);
    let enc_wide =
        Pivco::encode_with_options(&wide, PivcoOptions::pha().with_block_shift(10), &mut ctx)?;
    assert!(enc_wide.has_extra_bits());
    assert!(enc_wide.max_ebits() > 57);
    assert_eq!(enc_wide.raw_bits().len() % 8, 0);
    assert_arrays_eq!(enc_wide.into_array(), wide.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_natural_pointer_alignment_and_l1_workspace() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Construct one representative value per Pow2-Bin symbol (0..MAX_SYMS) across > 1 block.
    let vals: Vec<u64> = (0..2_048)
        .map(|i| {
            let sym = (i % MAX_SYMS) as u8;
            sym_max_value(sym)
        })
        .collect();
    let prim = PrimitiveArray::new(Buffer::from_iter(vals), Validity::NonNullable);
    let enc =
        Pivco::encode_with_options(&prim, PivcoOptions::pha().with_block_shift(10), &mut ctx)?;
    assert_eq!(enc.data().tree().rank_to_sym.len(), MAX_SYMS);

    let ws = DecodeWorkspace::for_tree(enc.data().tree(), enc.block_values());
    assert!(
        ws.allocated_bytes() <= 16 * 1024,
        "workspace exceeded 16 KiB L1 budget: {} bytes",
        ws.allocated_bytes()
    );
    assert!(enc.block_headers().is_aligned_to(Alignment::of::<u32>()));
    assert!(enc.tree_payload().is_aligned_to(Alignment::of::<u32>()));
    assert!(enc.raw_bits().is_aligned_to(Alignment::of::<u64>()));
    assert_arrays_eq!(enc.into_array(), prim.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_tree_wire_roundtrip_and_validation() -> VortexResult<()> {
    let mut counts = [0u64; MAX_SYMS];
    for (s, slot) in counts.iter_mut().enumerate().take(64) {
        *slot = ((s + 1) * 17) as u64;
    }
    for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
        for allow_flat in [false, true] {
            let tree = PivcoTree::build(&counts, mode, allow_flat);
            let bytes = tree.to_bytes();
            let decoded = PivcoTree::from_bytes(&bytes)?;
            assert_eq!(tree.rank_to_sym, decoded.rank_to_sym);
            assert_eq!(tree.is_order_preserving(), decoded.is_order_preserving());
            assert_eq!(bytes, decoded.to_bytes());
        }
    }

    // Invalid wire trees must fail cleanly.
    for bad in [
        vec![],
        vec![0x00],                   // truncated leaf
        vec![0x00, MAX_SYMS as u8],   // out-of-range symbol
        vec![0x01, 0x00, 1, 0x00, 1], // duplicate symbol
        vec![0x07],                   // invalid opcode
        vec![0x00, 0, 0x00],          // trailing byte
    ] {
        assert!(
            PivcoTree::from_bytes(&bad).is_err(),
            "expected err for {bad:?}"
        );
    }

    // Sanity check `encode_pow2_bin` covers full `u64` range.
    let (sym, ebits, _) = encode_pow2_bin(u64::MAX);
    assert_eq!(sym, (MAX_SYMS - 1) as u8);
    assert_eq!(ebits, 62);
    Ok(())
}

fn fnv1a_128(bytes: &[u8]) -> u128 {
    let mut hash: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    for &b in bytes {
        hash ^= u128::from(b);
        hash = hash.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    hash
}

#[test]
fn test_bernoulli_rans_tables_and_pinned_wire_bytes() -> VortexResult<()> {
    const PINNED: [(u128, [u16; 4]); 16] = [
        (0x91d9_fa87_5923_30cb_b4cc_b39b_046d_c53d, [1779, 2, 1, 1]),
        (0xa7a1_cafc_913e_de26_ec8c_409f_f035_ac31, [1567, 29, 1, 1]),
        (0x582e_232d_e7eb_198f_f475_a3aa_9571_9ae4, [1379, 52, 1, 1]),
        (0x451f_14cf_22d0_d122_7ad6_4716_ee2e_7dbd, [1214, 73, 1, 1]),
        (0xd55c_229b_df34_4d0b_2706_8576_72ca_8f2f, [1063, 85, 1, 1]),
        (0x3f3e_b281_9d79_297b_eb45_c92f_cb65_17be, [927, 92, 1, 1]),
        (0x4c20_73fa_e00d_953c_0577_35a5_b508_7324, [808, 96, 1, 1]),
        (0xb785_5b15_4cc3_8970_83ed_ed82_5c27_d119, [702, 98, 1, 1]),
        (0xbea1_a964_4f30_bbbd_976b_e0cf_08fe_eddd, [608, 99, 1, 1]),
        (0x5648_cd72_d9df_a6d1_f72a_6e3e_6aab_7f77, [525, 96, 1, 1]),
        (0x4fbf_4d7b_1f77_74ec_973b_e434_c60c_1bae, [452, 93, 1, 1]),
        (0x3509_bf57_9813_da99_1ef0_ed5c_9815_52ea, [389, 89, 1, 1]),
        (0xcc3b_ad7d_c514_978e_66f8_9514_0de3_270a, [333, 85, 1, 1]),
        (0x6692_93c5_0712_d20d_da7f_42fb_fcfc_5d1c, [284, 79, 2, 1]),
        (0x8767_17d6_92ab_f4eb_514d_a378_a0c5_d9cd, [241, 74, 2, 1]),
        (0xdb06_a16e_14ab_542f_4bb8_7237_e2cf_8161, [205, 68, 2, 1]),
    ];

    for (table_idx, &(expected_hash, expected_samples)) in PINNED.iter().enumerate() {
        let freqs = compute_bernoulli_freqs((table_idx + 1) as u64);
        assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), 2048);
        let mut le_bytes = [0u8; 512];
        for (i, &f) in freqs.iter().enumerate() {
            le_bytes[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
        }
        assert_eq!(fnv1a_128(&le_bytes), expected_hash);
        assert_eq!(
            [freqs[0x00], freqs[0x01], freqs[0x0F], freqs[0xFF]],
            expected_samples
        );
    }

    let mut ctx = SESSION.create_execution_ctx();
    let raw_vals: Vec<u32> = (0..128u32).map(|i| i & 1).collect();
    let mut all_const_vals = vec![0u32; 1024];
    all_const_vals.extend(std::iter::repeat_n(1u32, 1024));
    let mut sparse_one_vals = vec![0u32; 2048];
    for idx in [17usize, 503, 1029, 2001] {
        sparse_one_vals[idx] = 1;
    }
    let mut sparse_zero_vals = vec![1u32; 2048];
    for idx in [19usize, 509, 1031, 2003] {
        sparse_zero_vals[idx] = 0;
    }
    let mut rng = StdRng::seed_from_u64(0x91A5_0001);
    let rans_vals: Vec<u32> = (0..4096)
        .map(|_| u32::from(rng.random_range(0..100u32) < 10))
        .collect();

    let cases = [
        (
            "raw",
            raw_vals,
            10u8,
            BM_MARKER_RAW,
            8usize,
            0x9c9b_b7d2_9465_995b_e47d_da30_756f_9b19u128,
            20usize,
            0xc377_3c18_fb73_cb7b_e1fd_b982_5d9b_26bdu128,
        ),
        (
            "all_zero_one",
            all_const_vals,
            10,
            BM_MARKER_ALL_ZERO,
            12,
            0x0770_fc1a_976d_2f23_958e_3fae_44c4_b191,
            8,
            0x59c6_7af5_0465_9956_a33c_86e2_207a_66ee,
        ),
        (
            "sparse_one",
            sparse_one_vals,
            11,
            BM_MARKER_SPARSE_ONE,
            8,
            0x9cd7_557a_f465_995b_e47d_da42_cc2f_26a1,
            12,
            0xf1a2_eeb7_a91b_a82d_199c_4315_f242_aa36,
        ),
        (
            "sparse_zero",
            sparse_zero_vals,
            11,
            BM_MARKER_SPARSE_ZERO,
            8,
            0x9cd7_557a_f465_995b_e47d_da42_cc2f_26a1,
            12,
            0x20b6_7ba9_6a53_d308_16fc_519b_94ab_817d,
        ),
        (
            "static_rans",
            rans_vals,
            12,
            0x86,
            8,
            0x9dc5_c791_a965_995b_e47d_da8c_2550_677e,
            364,
            0xc918_bd93_e68a_22db_c1f1_4cd8_488f_1207,
        ),
    ];

    for (name, vals, shift, marker, hdr_len, hdr_hash, pay_len, pay_hash) in cases {
        let prim = PrimitiveArray::new(Buffer::from_iter(vals), Validity::NonNullable);
        let enc = Pivco::encode_with_options(
            &prim,
            PivcoOptions::pha().with_block_shift(shift),
            &mut ctx,
        )?;
        let headers = enc.data().block_headers().as_host();
        let payload = enc.data().tree_payload().as_host();
        assert_eq!(payload[0], marker, "{name}: marker mismatch");
        if name == "all_zero_one" {
            assert_eq!(payload[4], BM_MARKER_ALL_ONE);
        }
        assert_eq!(headers.len(), hdr_len, "{name}: header len");
        assert_eq!(fnv1a_128(headers.as_ref()), hdr_hash, "{name}: header hash");
        assert_eq!(payload.len(), pay_len, "{name}: payload len");
        assert_eq!(
            fnv1a_128(payload.as_ref()),
            pay_hash,
            "{name}: payload hash"
        );
        assert_arrays_eq!(enc.into_array(), prim.into_array(), &mut ctx);
    }
    Ok(())
}

// Keep `Arc` used for explicit construction checks if needed; verify untrimmed device-style
// `PivcoData` trims cleanly on serialize.
#[test]
fn test_untrimmed_windowed_slice_trims_on_serialize() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = make_wide_ebits_u64(3_500, 77);
    let enc =
        Pivco::encode_with_options(&prim, PivcoOptions::pha().with_block_shift(10), &mut ctx)?;
    // Simulate a zero-sync device slice: trimmed block_headers, untrimmed tree_payload & raw_bits.
    let stride = 8usize;
    let first_block = 1usize;
    let end_block = 3usize;
    let windowed_headers = enc
        .block_headers()
        .slice(first_block * stride..(end_block + 1) * stride);
    let slice_len = 1_500usize;
    let data = PivcoData::try_new(
        10,
        76,
        1024,
        0,
        0,
        Arc::clone(enc.data().tree()),
        windowed_headers,
        enc.tree_payload().clone(),
        enc.raw_bits().clone(),
    )?;
    let windowed =
        Pivco::try_new(prim.dtype().clone(), slice_len, data, Validity::NonNullable)?.into_array();
    let ser = PivcoPlugin
        .serialize(&windowed, &SESSION)?
        .vortex_expect("serialize windowed");
    let bufs: Vec<BufferHandle> = ser
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    assert!(bufs[1].len() < enc.tree_payload().len());
    assert!(bufs[2].len() < enc.raw_bits().len());
    let deser = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            windowed.dtype(),
            slice_len,
            &ser.metadata,
            &bufs,
            &ser.children,
        ),
        &SESSION,
    )?;
    let expected = prim.into_array().slice(1_100..2_600)?;
    assert_arrays_eq!(deser, expected, &mut ctx);
    Ok(())
}

#[test]
fn test_deserialize_rejects_usize_max_len_without_overflow() -> VortexResult<()> {
    let block_shift = crate::codec::DEFAULT_BLOCK_SHIFT;
    let block_values = 1u32 << block_shift;
    let meta = PivcoMetadata {
        offset: 0,
        last_block_len: block_values,
        block_shift: u32::from(block_shift),
        tree_bytes: EMPTY_TREE_BYTES.to_vec(),
        has_validity: false,
    };
    let empty_buf = BufferHandle::new_host(
        ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u64>()).freeze(),
    );
    let bufs = [empty_buf.clone(), empty_buf.clone(), empty_buf];
    let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
    let res = PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            &dtype,
            usize::MAX,
            &meta.encode_to_vec(),
            &bufs,
            &[],
        ),
        &SESSION,
    );
    assert!(res.is_err());
    Ok(())
}

#[rstest]
#[case::non_nullable_u32(
    PrimitiveArray::from_iter((0..256u32).map(|i| if i % 7 == 0 { i * 100 } else { i % 4 })),
    PivcoOptions::pha()
)]
#[case::nullable_i32(
    PrimitiveArray::from_option_iter(
        (0..256i32).map(|i| (i % 5 != 0).then_some(if i % 3 == 0 { i * 10 } else { i % 8 }))
    ),
    PivcoOptions::op_pha()
)]
#[case::multi_block_u64(
    make_wide_ebits_u64(2_200, 19),
    PivcoOptions::pha().with_block_shift(10)
)]
#[case::nullable_multi_block_i16(
    PrimitiveArray::from_option_iter(
        (0..1_400i16).map(|i| (i % 11 != 0).then_some(if i % 7 == 0 { i } else { i % 13 }))
    ),
    PivcoOptions::ph().with_block_shift(10)
)]
fn test_pivco_conformance(
    #[case] input: PrimitiveArray,
    #[case] opts: PivcoOptions,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let encoded = Pivco::encode_with_options(&input, opts, &mut ctx)?.into_array();
    test_array_consistency(&encoded, &mut ctx);
    test_cast_conformance(&encoded, &mut ctx);
    Ok(())
}

#[test]
fn test_deserialize_rejects_non_canonical_non_empty_offsets_and_trailing_bytes() -> VortexResult<()>
{
    let mut ctx = SESSION.create_execution_ctx();
    let input =
        PrimitiveArray::from_iter((0..128u32).map(|i| if i % 5 == 0 { 1000 + i } else { i % 4 }));
    let encoded = Pivco::encode(&input, &mut ctx)?.into_array();
    let serialized = PivcoPlugin
        .serialize(&encoded, &SESSION)?
        .vortex_expect("serialize pivco");
    let dtype = encoded.dtype();
    let len = encoded.len();

    let base_bufs: Vec<BufferHandle> = serialized
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    // Sanity check: unmodified serialized form deserializes cleanly.
    drop(PivcoPlugin.deserialize(
        ArrayDeserialization::new(
            crate::pivco_id(),
            dtype,
            len,
            &serialized.metadata,
            &base_bufs,
            &[],
        ),
        &SESSION,
    )?);

    // 1. Trailing bytes in `tree_payload` after `hdr[B].tree_byte_offset`.
    let mut padded_tree = ByteBufferMut::with_capacity_aligned(
        serialized.buffers[1].len() + 4,
        Alignment::of::<u32>(),
    );
    padded_tree.extend_from_slice(serialized.buffers[1].as_ref());
    padded_tree.extend_from_slice(&[0u8; 4]);
    let bufs_trailing_tree = [
        base_bufs[0].clone(),
        BufferHandle::new_host(padded_tree.freeze()),
        base_bufs[2].clone(),
    ];
    assert!(
        PivcoPlugin
            .deserialize(
                ArrayDeserialization::new(
                    crate::pivco_id(),
                    dtype,
                    len,
                    &serialized.metadata,
                    &bufs_trailing_tree,
                    &[],
                ),
                &SESSION,
            )
            .is_err()
    );

    // 2. Trailing 8-byte word in `raw_bits` after `hdr[B].raw_word_offset * 8`.
    let mut padded_raw = ByteBufferMut::with_capacity_aligned(
        serialized.buffers[2].len() + 8,
        Alignment::of::<u64>(),
    );
    padded_raw.extend_from_slice(serialized.buffers[2].as_ref());
    padded_raw.extend_from_slice(&[0u8; 8]);
    let bufs_trailing_raw = [
        base_bufs[0].clone(),
        base_bufs[1].clone(),
        BufferHandle::new_host(padded_raw.freeze()),
    ];
    assert!(
        PivcoPlugin
            .deserialize(
                ArrayDeserialization::new(
                    crate::pivco_id(),
                    dtype,
                    len,
                    &serialized.metadata,
                    &bufs_trailing_raw,
                    &[],
                ),
                &SESSION,
            )
            .is_err()
    );

    // 3. Non-zero `hdr[0].tree_byte_offset` (hidden base offset with matching 4-byte prefix).
    let mut shifted_hdr_tree =
        ByteBufferMut::with_capacity_aligned(serialized.buffers[0].len(), Alignment::of::<u32>());
    shifted_hdr_tree.extend_from_slice(serialized.buffers[0].as_ref());
    for entry in shifted_hdr_tree.as_chunks_mut::<8>().0 {
        let tree_off = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) + 4;
        entry[0..4].copy_from_slice(&tree_off.to_le_bytes());
    }
    let mut prefixed_tree = ByteBufferMut::with_capacity_aligned(
        serialized.buffers[1].len() + 4,
        Alignment::of::<u32>(),
    );
    prefixed_tree.extend_from_slice(&[0u8; 4]);
    prefixed_tree.extend_from_slice(serialized.buffers[1].as_ref());
    let bufs_nonzero_tree = [
        BufferHandle::new_host(shifted_hdr_tree.freeze()),
        BufferHandle::new_host(prefixed_tree.freeze()),
        base_bufs[2].clone(),
    ];
    assert!(
        PivcoPlugin
            .deserialize(
                ArrayDeserialization::new(
                    crate::pivco_id(),
                    dtype,
                    len,
                    &serialized.metadata,
                    &bufs_nonzero_tree,
                    &[],
                ),
                &SESSION,
            )
            .is_err()
    );

    // 4. Non-zero `hdr[0].raw_word_offset` (hidden base offset with matching 8-byte prefix).
    let mut shifted_hdr_raw =
        ByteBufferMut::with_capacity_aligned(serialized.buffers[0].len(), Alignment::of::<u32>());
    shifted_hdr_raw.extend_from_slice(serialized.buffers[0].as_ref());
    for entry in shifted_hdr_raw.as_chunks_mut::<8>().0 {
        let raw_off = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]) + 1;
        entry[4..8].copy_from_slice(&raw_off.to_le_bytes());
    }
    let mut prefixed_raw = ByteBufferMut::with_capacity_aligned(
        serialized.buffers[2].len() + 8,
        Alignment::of::<u64>(),
    );
    prefixed_raw.extend_from_slice(&[0u8; 8]);
    prefixed_raw.extend_from_slice(serialized.buffers[2].as_ref());
    let bufs_nonzero_raw = [
        BufferHandle::new_host(shifted_hdr_raw.freeze()),
        base_bufs[1].clone(),
        BufferHandle::new_host(prefixed_raw.freeze()),
    ];
    assert!(
        PivcoPlugin
            .deserialize(
                ArrayDeserialization::new(
                    crate::pivco_id(),
                    dtype,
                    len,
                    &serialized.metadata,
                    &bufs_nonzero_raw,
                    &[],
                ),
                &SESSION,
            )
            .is_err()
    );

    Ok(())
}

#[test]
fn test_simd_decode_merges_and_popcount_match_scalar() {
    #[derive(Clone, Copy)]
    enum Pattern {
        AllZero,
        AllOne,
        AltAA,
        Alt55,
        SkewLow,
        SkewHigh,
        Uniform,
    }

    let make_bm = |len: usize, pat: Pattern, seed: u64| -> Vec<u8> {
        let nbytes = len.div_ceil(8);
        let mut rng = StdRng::seed_from_u64(seed);
        match pat {
            Pattern::AllZero => vec![0u8; nbytes],
            Pattern::AllOne => vec![0xFFu8; nbytes],
            Pattern::AltAA => vec![0xAAu8; nbytes],
            Pattern::Alt55 => vec![0x55u8; nbytes],
            Pattern::SkewLow | Pattern::SkewHigh => {
                let mut bm = vec![0u8; nbytes];
                let thresh = if matches!(pat, Pattern::SkewLow) {
                    5u8
                } else {
                    95u8
                };
                for i in 0..len {
                    if rng.random_range(0..100u8) < thresh {
                        bm[i >> 3] |= 1u8 << (i & 7);
                    }
                }
                bm
            }
            Pattern::Uniform => (0..nbytes).map(|_| rng.random::<u8>()).collect(),
        }
    };

    let lengths = [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 513, 1_024,
    ];
    let patterns = [
        Pattern::AllZero,
        Pattern::AllOne,
        Pattern::AltAA,
        Pattern::Alt55,
        Pattern::SkewLow,
        Pattern::SkewHigh,
        Pattern::Uniform,
    ];

    for (pat_i, pat) in patterns.into_iter().enumerate() {
        for slack in [MERGE_OVERREAD, 0] {
            for &k in &lengths {
                let bm = make_bm(k, pat, 0xD00D_0000 + (pat_i as u64) * 997 + k as u64);
                let pop_simd = popcount_bits(&bm, k);
                let pop_scalar = popcount_bits_scalar(&bm, k);
                assert_eq!(pop_simd, pop_scalar);

                let k_right = pop_scalar;
                let k_left = k - k_right;
                let mut left = vec![0u8; k_left + slack];
                let mut right = vec![0u8; k_right + slack];
                for (i, b) in left[..k_left].iter_mut().enumerate() {
                    *b = ((i * 7 + 3) % 149) as u8;
                }
                for (i, b) in right[..k_right].iter_mut().enumerate() {
                    *b = ((i * 11 + 5) % 149) as u8;
                }

                // 1. vec_vec disjoint + in-place left + in-place right
                let mut expected_vv = vec![0u8; k];
                let mut actual_vv = vec![0u8; k];
                merge_vec_vec_scalar(&bm, k, &left, &right, &mut expected_vv);
                merge_vec_vec(&bm, k, &left, &right, &mut actual_vv);
                assert_eq!(actual_vv, expected_vv);

                let mut ip_left = vec![0u8; k + slack];
                ip_left[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `k_right == popcount_bits(&bm, k)` and `ip_left.len() >= k`.
                unsafe { merge_vec_vec_in_place_left(&bm, k, k_right, &right, &mut ip_left) };
                assert_eq!(&ip_left[..k], &expected_vv[..]);

                let mut ip_right = vec![0u8; k + slack];
                ip_right[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `k_left == k - popcount_bits(&bm, k)` and `ip_right.len() >= k`.
                unsafe { merge_vec_vec_in_place_right(&bm, k, &left, k_left, &mut ip_right) };
                assert_eq!(&ip_right[..k], &expected_vv[..]);

                // 2. cst_vec disjoint + in-place
                let mut expected_cv = vec![0u8; k];
                let mut actual_cv = vec![0u8; k];
                merge_cst_vec_scalar(&bm, k, 42, &right, &mut expected_cv);
                merge_cst_vec(&bm, k, 42, &right, &mut actual_cv);
                assert_eq!(actual_cv, expected_cv);

                let mut ip_cv = vec![0u8; k + slack];
                ip_cv[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `k_left == k - popcount_bits(&bm, k)`.
                unsafe { merge_cst_vec_in_place(&bm, k, 42, k_left, &mut ip_cv) };
                assert_eq!(&ip_cv[..k], &expected_cv[..]);

                // 3. vec_cst disjoint + in-place
                let mut expected_vc = vec![0u8; k];
                let mut actual_vc = vec![0u8; k];
                merge_vec_cst_scalar(&bm, k, &left, 99, &mut expected_vc);
                merge_vec_cst(&bm, k, &left, 99, &mut actual_vc);
                assert_eq!(actual_vc, expected_vc);

                let mut ip_vc = vec![0u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `k_right == popcount_bits(&bm, k)`.
                unsafe { merge_vec_cst_in_place(&bm, k, k_right, 99, &mut ip_vc) };
                assert_eq!(&ip_vc[..k], &expected_vc[..]);

                // 4. cst_cst
                let mut expected_cc = vec![0u8; k];
                let mut actual_cc = vec![0u8; k];
                merge_cst_cst_scalar(&bm, k, 17, 131, &mut expected_cc);
                merge_cst_cst(&bm, k, 17, 131, &mut actual_cc);
                assert_eq!(actual_cc, expected_cc);
            }
        }
    }
}

#[test]
fn test_simd_unpack_flat_codes_match_scalar() {
    let mut rng = StdRng::seed_from_u64(0xF1A7_51D0);
    let lengths = [
        0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 257,
    ];
    for depth in 2u8..=6 {
        let cardinality = 1usize << depth;
        let mut c2s = [0u8; 64];
        for (i, slot) in c2s.iter_mut().take(cardinality).enumerate() {
            *slot = ((i * 2 + 11) % MAX_SYMS) as u8;
        }
        for &n in &lengths {
            let ranks: Vec<u8> = (0..n)
                .map(|_| 5 + rng.random_range(0..cardinality as u8))
                .collect();
            let mut packed = Vec::new();
            pack_flat_codes(depth, &ranks, 5, &mut packed);

            let mut expected = vec![0u8; n];
            let mut actual = vec![0u8; n];
            unpack_flat_codes_scalar(depth, n, &packed, &c2s, &mut expected);
            unpack_flat_codes(depth, n, &packed, &c2s, &mut actual);
            assert_eq!(actual, expected, "depth={depth}, n={n}");
        }
    }
}

#[test]
fn test_simd_merge_exhaustive_16bit() {
    let mut left = [0u8; 16 + MERGE_OVERREAD];
    let mut right = [0u8; 16 + MERGE_OVERREAD];
    for i in 0..16 {
        left[i] = 10 + i as u8;
        right[i] = 100 + i as u8;
    }

    let mut actual = [0u8; 16];
    let mut expected = [0u8; 16];
    for mask in 0u32..=0xFFFF {
        let bm = [(mask & 0xFF) as u8, (mask >> 8) as u8];

        merge_vec_vec_scalar(&bm, 16, &left, &right, &mut expected);
        merge_vec_vec(&bm, 16, &left, &right, &mut actual);
        assert_eq!(actual, expected, "vec_vec mask={mask:#06x}");

        merge_cst_vec_scalar(&bm, 16, 42, &right, &mut expected);
        merge_cst_vec(&bm, 16, 42, &right, &mut actual);
        assert_eq!(actual, expected, "cst_vec mask={mask:#06x}");

        merge_vec_cst_scalar(&bm, 16, &left, 99, &mut expected);
        merge_vec_cst(&bm, 16, &left, 99, &mut actual);
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
    }
}

fn draw_signed_primitive(tc: &TestCase, len: usize) -> PrimitiveArray {
    let ptype = match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => PType::I8,
        1 => PType::I16,
        2 => PType::I32,
        _ => PType::I64,
    };
    let nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let validity = draw_validity_for(tc, nullability, len);
    let seed = tc.draw(gs::integers::<u64>());
    let mut rng = StdRng::seed_from_u64(seed);
    let pattern = tc.draw(gs::integers::<u8>().max_value(3));

    macro_rules! gen_signed {
        ($T:ty) => {{
            let vals: Vec<$T> = match pattern {
                0 => {
                    let v = rng.random::<$T>();
                    vec![v; len]
                }
                1 => (0..len)
                    .map(|_| {
                        let mag = rng.random_range(0..=30i8) as $T;
                        if rng.random::<bool>() { -mag } else { mag }
                    })
                    .collect(),
                2 => {
                    let extremes: [$T; 6] = [<$T>::MIN, <$T>::MIN + 1, -1, 0, 1, <$T>::MAX];
                    (0..len)
                        .map(|_| extremes[rng.random_range(0..extremes.len())])
                        .collect()
                }
                _ => (0..len).map(|_| rng.random::<$T>()).collect(),
            };
            PrimitiveArray::new(Buffer::from_iter(vals), validity)
        }};
    }

    match ptype {
        PType::I8 => gen_signed!(i8),
        PType::I16 => gen_signed!(i16),
        PType::I32 => gen_signed!(i32),
        PType::I64 => gen_signed!(i64),
        _ => unreachable!(),
    }
}

#[hegel::test(test_cases = 100, print_blob = true)]
fn hegel_zigzag_pivco_compute_ops(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let opts = draw_pivco_options(&tc);
    let len = match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => 0,
        1 => tc.draw(gs::integers::<usize>().min_value(1).max_value(128)),
        2 => tc.draw(gs::integers::<usize>().min_value(129).max_value(1_050)),
        _ => tc.draw(gs::integers::<usize>().min_value(1_051).max_value(2_500)),
    };
    let signed = draw_signed_primitive(&tc, len);
    let zz = zigzag_encode(signed.as_view()).vortex_expect("zigzag encode");
    let encoded_unsigned = zz
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .vortex_expect("zigzag encoded primitive");
    let pivco_child = Pivco::encode_with_options(&encoded_unsigned, opts, &mut ctx)
        .vortex_expect("encode zigzag unsigned child")
        .into_array();
    let fused = ZigZag::try_new(pivco_child)
        .vortex_expect("wrap ZigZag(Pivco)")
        .into_array();

    check_encoding_roundtrip_and_ops(
        &tc,
        &fused,
        &signed.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
    .vortex_expect("ZigZag(Pivco) roundtrip and ops");
}

#[test]
fn test_compute_pushdowns_execute_without_fallback() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = 4_500usize;
    let prim = PrimitiveArray::from_iter((0..len as u64).map(|i| match i % 20 {
        0..=14 => 0,
        15..=17 => 1,
        18 => 5,
        _ => 1_024 + (i % 64),
    }));
    let pivco =
        Pivco::encode_with_options(&prim, PivcoOptions::op_pha().with_block_shift(10), &mut ctx)?;

    // 1. SliceReduce returns `Some` and matches canonical.
    let sliced = <Pivco as SliceReduce>::slice(pivco.as_view(), 500..3_600)?
        .vortex_expect("SliceReduce must handle Pivco");
    assert_arrays_eq!(
        sliced,
        prim.clone().into_array().slice(500..3_600)?,
        &mut ctx
    );

    // 2. CompareKernel (`Eq` and `Lt`) returns `Some` on OP-PHA and matches canonical.
    for (op, rhs_val) in [
        (CompareOperator::Eq, 1u64),
        (CompareOperator::NotEq, 5u64),
        (CompareOperator::Lt, 5u64),
        (CompareOperator::Gte, 32u64),
    ] {
        let rhs = ConstantArray::new(Scalar::from(rhs_val), len).into_array();
        let actual = <Pivco as CompareKernel>::compare(pivco.as_view(), &rhs, op, &mut ctx)?
            .vortex_expect("CompareKernel must push down OP-PHA predicate");
        let expected = prim
            .clone()
            .into_array()
            .compare(rhs, op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    // 3. FilterKernel (sparse mask <= 1/8 selectivity) returns `Some` and matches canonical.
    let mask = Mask::from_iter((0..len).map(|i| i % 37 == 0));
    let filtered = <Pivco as FilterKernel>::filter(pivco.as_view(), &mask, &mut ctx)?
        .vortex_expect("FilterKernel must push down sparse mask");
    assert_arrays_eq!(filtered, prim.clone().into_array().filter(mask)?, &mut ctx);

    // 4. TakeExecute (sparse indices <= 1/8 selectivity, both ordered and scattered) returns `Some`.
    let scattered_idx = PrimitiveArray::from_iter([
        4_499u32, 0, 1_024, 2_050, 7, 3_100, 1_025, 1_026, 1_027, 1_028, 1_029,
    ]);
    let taken = <Pivco as TakeExecute>::take(
        pivco.as_view(),
        &scattered_idx.clone().into_array(),
        &mut ctx,
    )?
    .vortex_expect("TakeExecute must push down sparse take");
    assert_arrays_eq!(
        taken,
        prim.into_array().take(scattered_idx.into_array())?,
        &mut ctx
    );

    // 5. Fused `PivcoZigZagKernel` executes `ZigZag(Pivco)` directly without intermediate unsigned buffer.
    let signed = PrimitiveArray::from_iter((0..2_200i32).map(|i| if i % 2 == 0 { i } else { -i }));
    let zz = zigzag_encode(signed.as_view())?;
    let unsigned = zz.encoded().clone().execute::<PrimitiveArray>(&mut ctx)?;
    let child = Pivco::encode_with_options(
        &unsigned,
        PivcoOptions::pha().with_block_shift(10),
        &mut ctx,
    )?;
    let fused = ZigZag::try_new(child.clone().into_array())?;
    let fused_out = PivcoZigZagKernel
        .execute_parent(
            child.as_view(),
            fused.as_view(),
            ZigZagSlots::ENCODED,
            &mut ctx,
        )?
        .vortex_expect("PivcoZigZagKernel must execute ZigZag(Pivco)");
    assert_arrays_eq!(fused_out, signed.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_compare_edge_cases_shift13_u64_and_root_tail_mask() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Non-multiple-of-64 length at block_shift = 13 to exercise root tail masking + u64 extremes.
    let len = 8_219usize;
    let prim = PrimitiveArray::from_iter((0..len as u64).map(|i| match i % 7 {
        0..=3 => 0,
        4 => 1,
        5 => 31,
        _ => u64::MAX,
    }));
    let pivco =
        Pivco::encode_with_options(&prim, PivcoOptions::op_pha().with_block_shift(13), &mut ctx)?
            .into_array();

    for rhs_val in [0u64, 1, 31, 32, 64, u64::MAX] {
        let rhs = ConstantArray::new(Scalar::from(rhs_val), len).into_array();
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ] {
            let actual = pivco
                .clone()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected =
                prim.clone()
                    .into_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    // Signed negative constant against non-negative signed PivcoArray (`i32` with nulls).
    let signed_nonneg = PrimitiveArray::from_option_iter(
        (0..1_100i32).map(|i| if i % 11 == 0 { None } else { Some(i % 19) }),
    );
    let signed_pivco = Pivco::encode_with_options(
        &signed_nonneg,
        PivcoOptions::op_pha().with_block_shift(10),
        &mut ctx,
    )?
    .into_array();
    let neg_rhs = ConstantArray::new(Scalar::from(-5i32), 1_100).into_array();
    for op in [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ] {
        let actual = signed_pivco
            .clone()
            .compare(neg_rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let expected = signed_nonneg.clone().into_array().compare(
            neg_rhs.clone(),
            op,
            CompareMode::TOTAL_ORDER,
        )?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }
    Ok(())
}

#[test]
fn test_simd_pack_64_bytes01_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x6401_51D0);
    for case in 0..256u32 {
        let chunk: [u8; 64] = match case {
            0 => [0u8; 64],
            1 => [1u8; 64],
            2..=65 => {
                let mut arr = [0u8; 64];
                arr[(case - 2) as usize] = 1;
                arr
            }
            _ => std::array::from_fn(|_| rng.random_range(0..=1u8)),
        };
        assert_eq!(pack_64_bytes01(&chunk), pack_64_bytes01_scalar(&chunk));
    }
}

#[test]
fn test_simd_pack_flat_codes_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0xE0C0_DE55);
    let lengths = [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 257,
    ];
    for depth in 2u8..=6 {
        let cardinality = 1u8 << depth;
        for base_rank in [0u8, 3, 19] {
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n)
                    .map(|_| base_rank + rng.random_range(0..cardinality))
                    .collect();
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                pack_flat_codes_scalar(depth, &ranks, base_rank, &mut expected);
                pack_flat_codes(depth, &ranks, base_rank, &mut actual);
                assert_eq!(actual, expected, "depth={depth}, base={base_rank}, n={n}");
            }
        }
    }
}

#[test]
fn test_simd_partition_ranks_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9A71_7100);
    let lengths = [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 513,
    ];
    for pivot in [0u8, 1, 16, 127, 128, 255] {
        for &n in &lengths {
            let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
            let bm_bytes = n.div_ceil(8);
            let mut bm_exp = vec![0u8; bm_bytes];
            let mut l_exp = vec![0u8; n + 8];
            let mut r_exp = vec![0u8; n + 8];
            let k_exp = partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);

            let mut bm_act = vec![0u8; bm_bytes];
            let mut l_act = vec![0u8; n + 8];
            let mut r_act = vec![0u8; n + 8];
            let k_act =
                partition_ranks_by_pivot(&ranks, pivot, &mut bm_act, &mut l_act, &mut r_act);

            assert_eq!(k_act, k_exp, "pivot={pivot}, n={n}");
            assert_eq!(bm_act, bm_exp, "pivot={pivot}, n={n}");
            assert_eq!(&l_act[..n - k_exp], &l_exp[..n - k_exp]);
            assert_eq!(&r_act[..k_exp], &r_exp[..k_exp]);
        }
    }
}

#[test]
fn test_estimate_compressed_bits_tracks_modes_and_validates_inputs() -> VortexResult<()> {
    let mut skewed = [0u64; MAX_SYMS];
    skewed[0] = 14_700;
    skewed[1] = 1_300;
    skewed[2] = 384;
    let total = 16_384usize;

    let (bits_ph, _) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::ph())?;
    let (bits_pha, _) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::pha())?;
    let (bits_op, is_op) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::op_pha())?;
    assert!(is_op);
    assert!(
        bits_pha < bits_ph,
        "PHA ({bits_pha}) should estimate fewer bits than PH ({bits_ph}) on 90% skewed stream"
    );
    assert!(bits_op > 0);

    // Cross-check estimator against real `Pivco::encode_with_options` payload sizes.
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(7);
    let real_prim = PrimitiveArray::from_iter((0..total).map(|_| {
        let u = rng.random_range(0..1000u32);
        if u < 850 {
            0u64
        } else if u < 970 {
            1
        } else if u < 995 {
            2
        } else {
            rng.random_range(3..1_024)
        }
    }));
    let mut real_counts = [0u64; MAX_SYMS];
    for &v in real_prim.as_slice::<u64>() {
        let (sym, _) = crate::pow2_bin::pow2_sym_and_ebits(v);
        real_counts[sym] += 1;
    }
    for opts in [PivcoOptions::ph(), PivcoOptions::pha()] {
        let (est_bits, _) = estimate_compressed_bits(&real_counts, total, 4_096, opts)?;
        let encoded = Pivco::encode_with_options(&real_prim, opts, &mut ctx)?;
        let actual_payload_bits = (encoded.tree_payload().len() + encoded.raw_bits().len()) * 8;
        let diff = est_bits.abs_diff(actual_payload_bits);
        assert!(
            diff * 100 <= actual_payload_bits * 15,
            "estimate ({est_bits} bits) diverged from actual payload ({actual_payload_bits} bits) for {opts:?}"
        );
    }

    let (bits_with_nulls, _) =
        estimate_compressed_bits(&skewed, total + 1_000, 4_096, PivcoOptions::pha())?;
    assert!(bits_with_nulls >= bits_pha);

    assert_eq!(
        estimate_compressed_bits(&[0u64; MAX_SYMS], 0, 4_096, PivcoOptions::pha())?,
        (0, true)
    );
    assert!(estimate_compressed_bits(&skewed, total, 0, PivcoOptions::pha()).is_err());
    assert!(estimate_compressed_bits(&skewed, total - 1, 4_096, PivcoOptions::pha()).is_err());
    Ok(())
}
