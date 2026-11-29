// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use onpair::CompactDictionaryView;
use prost::Message;
use rstest::rstest;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::compute::conformance::filter::test_filter_conformance;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::compute::conformance::hegel::draw_validity_for;
use vortex_array::compute::conformance::take::test_take_conformance;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

use crate::DEFAULT_CONFIG;
use crate::OnPair;
use crate::OnPairArrayExt;
use crate::OnPairArraySlotsExt;
use crate::OnPairMetadata;
use crate::compress::onpair_compress;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    crate::initialize(&session);
    session
});

fn compress_onpair(
    array: &vortex_array::ArrayRef,
    ctx: &mut vortex_array::ExecutionCtx,
) -> vortex_error::VortexResult<crate::OnPairArray> {
    onpair_compress(array, DEFAULT_CONFIG, ctx)?
        .try_downcast::<OnPair>()
        .map_err(|array| {
            vortex_error::vortex_err!("expected OnPair array, got {}", array.encoding_id())
        })
}

fn sample_input() -> VarBinArray {
    VarBinArray::from_iter(
        [
            Some("https://www.example.com/page"),
            Some("https://www.example.com/data"),
            Some("https://www.test.org/page"),
            Some("ftp://files.example.com/x"),
            Some("https://www.example.com/page"),
        ],
        DType::Utf8(Nullability::NonNullable),
    )
}

#[test]
fn test_direct_offset_builder() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_input();
    let encoded = compress_onpair(input.as_ref(), &mut ctx)?;
    let mut builder = VarBinBuilder::<i32>::with_capacity_in(
        input.dtype().clone(),
        input.len(),
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );
    encoded
        .into_array()
        .append_to_builder(&mut builder, &mut ctx)?;
    assert_arrays_eq!(builder.finish_into_varbin(), input, &mut ctx);
    Ok(())
}

#[test]
fn test_onpair_rejects_100k_token_dictionary() -> vortex_error::VortexResult<()> {
    let num_tokens = 100_000usize;
    let mut tokens = Vec::with_capacity(num_tokens);
    tokens.extend((u8::MIN..=u8::MAX).map(|byte| vec![byte]));
    let additional_tokens = u32::try_from(num_tokens - tokens.len())?;
    tokens.extend((0..additional_tokens).map(|value| {
        let bytes = value.to_be_bytes();
        bytes[1..].to_vec()
    }));
    tokens.sort_unstable();

    let mut dict_bytes = Vec::new();
    let mut dict_offsets = Vec::with_capacity(num_tokens + 1);
    dict_offsets.push(0u32);
    for token in tokens {
        dict_bytes.extend_from_slice(&token);
        dict_offsets.push(u32::try_from(dict_bytes.len())?);
    }
    dict_bytes.resize(dict_bytes.len() + onpair::MAX_TOKEN_SIZE, 0);

    assert!(CompactDictionaryView::validate_safety(&dict_bytes, &dict_offsets).is_err());
    Ok(())
}

/// Dictionary safety is validated lazily — construction stays lightweight, and
/// a structurally corrupt dictionary is rejected by the first operation that
/// decodes or searches through it, including on derived (sliced) arrays.
#[cfg_attr(miri, ignore)]
#[test]
fn test_corrupt_dictionary_rejected_on_first_use() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&sample_input().into_array(), &mut ctx)?;
    let view = arr.as_view();

    // Chop one byte off the blob so the trailing read-padding invariant fails.
    let truncated = view.dict_bytes().slice(0..view.dict_bytes().len() - 1);
    let corrupt = OnPair::try_new(
        view.dtype().clone(),
        BufferHandle::new_host(truncated),
        view.dict_offsets().clone(),
        view.codes().clone(),
        view.codes_offsets().clone(),
        view.uncompressed_lengths().clone(),
        view.array_validity(),
    )?;

    let sliced = corrupt.clone().into_array().slice(1..3)?;
    // Canonical decode, random access, and ops on a derived slice all pass
    // through the same validation door.
    assert!(
        corrupt
            .clone()
            .into_array()
            .execute::<VarBinViewArray>(&mut ctx)
            .is_err()
    );
    assert!(corrupt.into_array().execute_scalar(0, &mut ctx).is_err());
    assert!(sliced.execute::<VarBinViewArray>(&mut ctx).is_err());
    Ok(())
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_metadata_golden() {
    check_metadata(
        "onpair.metadata",
        &OnPairMetadata {
            uncompressed_lengths_ptype: PType::I32 as i32,
            dict_size: 4096,
            codes_len: 128_000,
            dict_offsets_ptype: PType::U32 as i32,
            codes_ptype: PType::U16 as i32,
            codes_offsets_ptype: PType::U32 as i32,
        }
        .encode_to_vec(),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_roundtrip() -> vortex_error::VortexResult<()> {
    let input = sample_input();

    let mut ctx = SESSION.create_execution_ctx();
    let compressed = onpair_compress(&input.clone().into_array(), DEFAULT_CONFIG, &mut ctx)?;
    assert!(compressed.clone().into_array().is::<OnPair>());

    assert_arrays_eq!(compressed, input, &mut ctx);
    Ok(())
}

/// The `u64` `codes_offsets` branch only engages past `u32::MAX` tokens (a
/// multi-GiB chunk), so exercise the read path by widening a small array's
/// `codes_offsets` child to `u64` by hand and asserting the decode paths
/// (canonical and the compressed-domain equality compare, which builds a
/// `CodesWindow`) treat it identically to the default `u32` width.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_u64_codes_offsets() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let narrow = compress_onpair(&sample_input().into_array(), &mut ctx)?;

    // Rebuild with only codes_offsets widened to u64; every other child is the
    // input's, so the two arrays differ solely in codes_offsets width.
    let wide = {
        let view = narrow.as_view();
        let wide_offsets = view
            .codes_offsets()
            .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        OnPair::try_new(
            view.dtype().clone(),
            view.dict_bytes_handle().clone(),
            view.dict_offsets().clone(),
            view.codes().clone(),
            wide_offsets,
            view.uncompressed_lengths().clone(),
            view.array_validity(),
        )?
    };
    assert_eq!(
        wide.as_view().codes_offsets().dtype(),
        &DType::Primitive(PType::U64, Nullability::NonNullable)
    );

    // Both widths must decode to the original input.
    assert_arrays_eq!(wide, sample_input(), &mut ctx);
    assert_arrays_eq!(narrow, sample_input(), &mut ctx);

    // Equality compare drives CodesWindow over the u64 codes_offsets.
    let needle = ConstantArray::new("https://www.example.com/page", wide.len()).into_array();
    let eq = wide
        .into_array()
        .compare(needle, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        &eq,
        &BoolArray::from_iter([true, false, false, false, true]),
        &mut ctx
    );
    Ok(())
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_nullable_canonicalize() -> vortex_error::VortexResult<()> {
    let input = VarBinArray::from_iter(
        [Some("a"), None, Some("bbb"), None, Some("ccccc")],
        DType::Utf8(Nullability::Nullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&input.clone().into_array(), DEFAULT_CONFIG, &mut ctx)?;
    assert_arrays_eq!(arr, input, &mut ctx);
    Ok(())
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_scalar_at() -> vortex_error::VortexResult<()> {
    let input = sample_input();
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&input.into_array(), DEFAULT_CONFIG, &mut ctx)?;
    let s = arr.into_array().execute_scalar(2, &mut ctx)?;
    let v = s.as_utf8().value().unwrap();
    assert_eq!(v.as_bytes(), b"https://www.test.org/page");
    Ok(())
}

/// `scalar_at` must decode only the requested row's code window — fetching
/// its two `codes_offsets` boundaries via point lookup, not by materialising
/// the whole `codes_offsets`/`codes` children. Verify correctness at several
/// indices (including the last row) on a full array, and on a *sliced* array
/// where `codes_offsets` is itself a narrowed view and the row index is
/// relative to the slice.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_scalar_at_window() -> vortex_error::VortexResult<()> {
    let n = 2_000usize;
    let strings: Vec<String> = (0..n)
        .map(|i| format!("https://www.example.com/items/{i:08}/page?q={i}"))
        .collect();
    let varbin = VarBinArray::from_iter(
        strings.iter().map(|s| Some(s.as_bytes())),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&varbin.into_array(), DEFAULT_CONFIG, &mut ctx)?.into_array();

    for &i in &[0usize, 1, 999, 1000, n - 1] {
        let got = arr.execute_scalar(i, &mut ctx)?;
        assert_eq!(
            got.as_utf8().value().unwrap().as_bytes(),
            strings[i].as_bytes(),
            "full array row {i}"
        );
    }

    // Sliced array: `codes_offsets` is narrowed (first boundary > 0), so the
    // point lookup must resolve indices relative to the slice.
    let (start, end) = (700usize, 1300usize);
    let sliced = arr.slice(start..end)?.optimize_ctx(&SESSION)?;
    assert!(sliced.is::<OnPair>(), "slice dropped OnPair encoding");
    for &j in &[0usize, 1, 300, end - start - 1] {
        let got = sliced.execute_scalar(j, &mut ctx)?;
        assert_eq!(
            got.as_utf8().value().unwrap().as_bytes(),
            strings[start + j].as_bytes(),
            "sliced row {j}"
        );
    }
    Ok(())
}

/// The hot decode loop is 4×-unrolled with a scalar tail. Anything that
/// lands in the tail (1-3 leftover tokens, or zero total tokens) must
/// produce the same bytes as the unrolled body. Hit every row-count
/// near the boundary.
#[cfg_attr(miri, ignore)]
#[rstest::rstest]
#[case::n_1(1)]
#[case::n_2(2)]
#[case::n_3(3)]
#[case::n_4(4)]
#[case::n_5(5)]
#[case::n_7(7)]
#[case::n_8(8)]
#[case::n_9(9)]
fn test_onpair_unroll_tail_boundaries(#[case] n: usize) -> vortex_error::VortexResult<()> {
    let words: &[&str] = &["a", "bb", "ccc", "https://www.example.com/x"];
    let strings: Vec<&str> = (0..n).map(|i| words[i % words.len()]).collect();
    let input = VarBinArray::from_iter(
        strings.iter().map(|s| Some(*s)),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&input.into_array(), DEFAULT_CONFIG, &mut ctx)?;
    assert_arrays_eq!(arr, VarBinViewArray::from_iter_str(&strings), &mut ctx);
    Ok(())
}

/// Empty array — the unroll path must short-circuit cleanly.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_empty() -> vortex_error::VortexResult<()> {
    let input = VarBinArray::from_iter(
        std::iter::empty::<Option<&str>>(),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&input.clone().into_array(), DEFAULT_CONFIG, &mut ctx)?;
    assert_arrays_eq!(arr, input, &mut ctx);
    Ok(())
}

/// All-null input is already represented optimally by a constant null array.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_all_null() -> vortex_error::VortexResult<()> {
    let input = VarBinArray::from_iter(
        [None::<&str>, None, None],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&input, DEFAULT_CONFIG, &mut ctx)?;

    assert!(arr.is::<Constant>());
    assert_arrays_eq!(arr, input, &mut ctx);
    Ok(())
}

/// Filter must share the dictionary — never recompress (this is the
/// regression cause on TPC-H Q22 SF=10). Exercise both selectivities
/// and check that the result is bit-exact and still an OnPairArray.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_filter_shares_dict() -> vortex_error::VortexResult<()> {
    let n = 5_000usize;
    let strings: Vec<String> = (0..n)
        .map(|i| format!("https://www.example.com/items/{i:08}"))
        .collect();
    let varbin = VarBinArray::from_iter(
        strings.iter().map(|s| Some(s.as_bytes())),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&varbin.into_array(), &mut ctx)?;

    // Keep every 7th row.
    let keep: Vec<bool> = (0..n).map(|i| i % 7 == 0).collect();
    let mask = vortex_mask::Mask::from_iter(keep.iter().copied());
    let expected: Vec<&str> = strings
        .iter()
        .enumerate()
        .filter_map(|(i, s)| keep[i].then_some(s.as_str()))
        .collect();

    let mut filter_ctx = SESSION.create_execution_ctx();
    let filtered = <OnPair as FilterKernel>::filter(arr.as_view(), &mask, &mut filter_ctx)?
        .expect("OnPair filter must return Some");
    assert!(
        filtered.is::<OnPair>(),
        "filter dropped OnPair encoding: got {}",
        filtered.encoding_id()
    );
    let typed = filtered
        .try_downcast::<OnPair>()
        .map_err(|_| vortex_error::vortex_err!("filter result was not OnPair"))?;
    assert_eq!(typed.dict_bytes().as_ptr(), arr.dict_bytes().as_ptr());
    assert_eq!(typed.dict_bytes().as_slice(), arr.dict_bytes().as_slice());
    assert_eq!(typed.dict_offsets().len(), arr.dict_offsets().len());
    assert_eq!(typed.len(), expected.len());

    assert_arrays_eq!(typed, VarBinViewArray::from_iter_str(&expected), &mut ctx);
    Ok(())
}

/// Rebuild an OnPair array, swapping `codes_offsets` for a narrowed
/// (smaller-ptype) primitive copy. Used by the narrowed-child
/// regression tests below.
#[expect(clippy::cognitive_complexity)]
fn narrow_codes_offsets(arr: &crate::OnPairArray, target: PType) -> crate::OnPairArray {
    let view = arr.as_view();
    let mut ctx = SESSION.create_execution_ctx();
    let original = view
        .codes_offsets()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();

    let narrowed_array = match_each_integer_ptype!(original.ptype(), |SRC| {
        let src = original.as_slice::<SRC>();
        match_each_integer_ptype!(target, |DST| {
            let mut buf = BufferMut::<DST>::with_capacity(src.len());
            for &v in src {
                #[allow(
                    clippy::unnecessary_cast,
                    reason = "macro-generated SRC may already be u64"
                )]
                buf.push(DST::try_from(v as u64).expect("value must fit in target ptype"));
            }
            PrimitiveArray::new(buf.freeze(), Validity::NonNullable).into_array()
        })
    });

    unsafe {
        OnPair::new_unchecked(
            view.dtype().clone(),
            view.data().clone(),
            view.dict_offsets().clone(),
            view.codes().clone(),
            narrowed_array,
            view.uncompressed_lengths().clone(),
            view.array_validity(),
        )
    }
}

/// Regression: the cascading compressor can narrow `codes_offsets`
/// from u32 → u16 when every row's token count is small. The previous
/// `filter` impl read the child as `as_slice::<u32>()` and panicked
/// with `Other error: Attempted to get slice of type u32 from array
/// of type u16`. The fix dispatches via `match_each_integer_ptype!`.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_filter_with_narrowed_codes_offsets_u16() -> vortex_error::VortexResult<()> {
    let n = 200usize;
    // Short rows so per-row token counts stay small and codes_offsets
    // values fit in u16. (We narrow manually below regardless — this
    // matches the shape the cascading compressor produces in the
    // wild.)
    let strings: Vec<String> = (0..n).map(|i| format!("r{:03}", i)).collect();
    let varbin = VarBinArray::from_iter(
        strings.iter().map(|s| Some(s.as_bytes())),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&varbin.into_array(), &mut ctx)?;

    // Force `codes_offsets` to u16 so the panicking pre-fix
    // `as_slice::<u32>()` would fire.
    let arr = narrow_codes_offsets(&arr, PType::U16);
    assert_eq!(
        arr.as_view().codes_offsets().dtype().as_ptype(),
        PType::U16,
        "codes_offsets must be u16 to exercise the regression path"
    );

    let keep: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let mask = vortex_mask::Mask::from_iter(keep.iter().copied());
    let expected: Vec<&str> = strings
        .iter()
        .enumerate()
        .filter_map(|(i, s)| keep[i].then_some(s.as_str()))
        .collect();

    let mut filter_ctx = SESSION.create_execution_ctx();
    // Pre-fix: this call panics with "Attempted to get slice of type
    // u32 from array of type u16". Post-fix: succeeds.
    let filtered = <OnPair as FilterKernel>::filter(arr.as_view(), &mask, &mut filter_ctx)?
        .expect("OnPair filter must return Some");
    let typed = filtered
        .try_downcast::<OnPair>()
        .map_err(|_| vortex_error::vortex_err!("filter result was not OnPair"))?;
    assert_eq!(typed.len(), expected.len());

    assert_arrays_eq!(typed, VarBinViewArray::from_iter_str(&expected), &mut ctx);
    Ok(())
}

/// Same regression, narrowed to u8 (smallest possible ptype) — extra
/// coverage that the macro dispatch handles every integer ptype the
/// cascading compressor might pick.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_filter_with_narrowed_codes_offsets_u8() -> vortex_error::VortexResult<()> {
    let n = 100usize;
    let strings: Vec<String> = (0..n).map(|i| format!("{i}")).collect();
    let varbin = VarBinArray::from_iter(
        strings.iter().map(|s| Some(s.as_bytes())),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&varbin.into_array(), &mut ctx)?;
    let arr = narrow_codes_offsets(&arr, PType::U8);
    assert_eq!(arr.as_view().codes_offsets().dtype().as_ptype(), PType::U8);

    let mask = vortex_mask::Mask::from_iter((0..n).map(|i| i % 2 == 0));

    let mut filter_ctx = SESSION.create_execution_ctx();
    let filtered = <OnPair as FilterKernel>::filter(arr.as_view(), &mask, &mut filter_ctx)?
        .expect("OnPair filter must return Some");
    assert_arrays_eq!(
        filtered,
        VarBinViewArray::from_iter_str(strings.iter().step_by(2)),
        &mut ctx
    );
    Ok(())
}

/// Regression: canonicalising a *sliced* OnPair array. `slice` keeps the full
/// `codes` child and only narrows `codes_offsets`, so a sliced array has a
/// non-contiguous code window (`code_start > 0` and/or `code_end <
/// codes.len()`). `onpair_decode_views` must decode exactly that window;
/// decoding the whole `codes` stream — as a boundary-agnostic whole-column
/// decoder would — yields the wrong bytes (and over-runs the output) for any
/// partial slice. `filter` never produces this shape (it rebuilds `codes`
/// contiguously), so the existing filter tests do not cover it.
#[cfg_attr(miri, ignore)]
#[test]
fn test_onpair_slice_canonicalize() -> vortex_error::VortexResult<()> {
    let n = 5_000usize;
    let strings: Vec<String> = (0..n)
        .map(|i| format!("https://www.example.com/items/{i:08}"))
        .collect();
    let varbin = VarBinArray::from_iter(
        strings.iter().map(|s| Some(s.as_bytes())),
        DType::Utf8(Nullability::NonNullable),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arr = onpair_compress(&varbin.into_array(), DEFAULT_CONFIG, &mut ctx)?.into_array();

    // interior (start>0, end<n), LIMIT-like (start=0, end<n), tail (start>0,
    // end=n), and a near-full window.
    for (start, end) in [(1234usize, 1240usize), (0, 7), (4993, n), (1, n - 1)] {
        let sliced = arr.clone().slice(start..end)?.optimize_ctx(&SESSION)?;
        assert_eq!(sliced.len(), end - start);
        assert!(
            sliced.is::<OnPair>(),
            "slice dropped OnPair encoding: got {}",
            sliced.encoding_id()
        );

        assert_arrays_eq!(
            sliced,
            VarBinViewArray::from_iter_str(&strings[start..end]),
            &mut ctx
        );
    }
    Ok(())
}

#[test]
fn test_onpair_rejects_impossible_uncompressed_lengths() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let valid = compress_onpair(&sample_input().into_array(), &mut ctx)?;
    let lengths = [
        PrimitiveArray::from_iter([i32::MAX, 1, 1, 1, 1]).into_array(),
        PrimitiveArray::from_iter([-1i32, 1, 1, 1, 1]).into_array(),
        PrimitiveArray::from_iter([u64::MAX, 1, 1, 1, 1]).into_array(),
        PrimitiveArray::from_iter([0u32; 5]).into_array(),
    ];
    for lengths in lengths {
        let view = valid.as_view();
        let invalid = OnPair::try_new(
            view.dtype().clone(),
            view.dict_bytes_handle().clone(),
            view.dict_offsets().clone(),
            view.codes().clone(),
            view.codes_offsets().clone(),
            lengths,
            view.array_validity(),
        )?;
        let invalid = invalid.into_array();
        assert!(invalid.execute_scalar(0, &mut ctx).is_err());
        assert!(invalid.execute::<VarBinViewArray>(&mut ctx).is_err());
    }
    Ok(())
}

fn take_input() -> VarBinArray {
    VarBinArray::from_iter(
        (0..2_000).map(|i| (i % 11 != 0).then(|| format!("https://www.example.com/items/{i:06}"))),
        DType::Utf8(Nullability::Nullable),
    )
}

#[test]
fn test_onpair_take_conformance() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&take_input().into_array(), &mut ctx)?;
    test_take_conformance(&arr.into_array(), &mut ctx);
    Ok(())
}

/// A repeated probe reads each row's codes boundaries and decoded length through the children's
/// own probes, so it must match the input in any order, also from a slice.
#[test]
fn test_onpair_probe_consistency() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = take_input().into_array();
    let encoded = compress_onpair(&input, &mut ctx)?.into_array();

    for (array, expected) in [
        (encoded.clone(), input.clone()),
        (
            encoded.slice(7..1_500)?.optimize_ctx(&SESSION)?,
            input.slice(7..1_500)?,
        ),
    ] {
        assert!(array.is::<OnPair>());

        let mut probe = array.repeated_probe();
        let order = (0..array.len()).rev().chain((0..array.len()).step_by(13));
        for index in order {
            assert_eq!(
                probe.execute_scalar(index, &mut ctx)?,
                expected.execute_scalar(index, &mut ctx)?,
                "row {index}"
            );
        }

        test_array_consistency(&array, &mut ctx);
        test_filter_conformance(&array, &mut ctx);
    }

    Ok(())
}

#[rstest::rstest]
#[case::utf8(sample_input())]
#[case::utf8_nullable(VarBinArray::from_iter(
    [Some("hello"), None, Some("world"), Some("test"), None],
    DType::Utf8(Nullability::Nullable),
))]
#[case::binary(VarBinArray::from_iter(
    [b"alpha".as_slice(), b"beta", b"gamma", b"delta", b"epsilon"].map(Some),
    DType::Binary(Nullability::NonNullable),
))]
#[case::binary_nullable(VarBinArray::from_iter(
    [Some(b"foo".as_slice()), None, Some(b"bar"), None, Some(b"baz")],
    DType::Binary(Nullability::Nullable),
))]
#[case::single(VarBinArray::from_iter(
    ["single element"].map(Some),
    DType::Utf8(Nullability::NonNullable),
))]
#[case::empty_strings(VarBinArray::from_iter(
    ["", "test", "", "hello", ""].map(Some),
    DType::Utf8(Nullability::NonNullable),
))]
fn test_onpair_consistency_and_filter_conformance(
    #[case] varbin: VarBinArray,
) -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let encoded = compress_onpair(&varbin.into_array(), &mut ctx)?.into_array();
    test_array_consistency(&encoded, &mut ctx);
    test_filter_conformance(&encoded, &mut ctx);
    if encoded.len() > 2 {
        let sliced = encoded
            .slice(1..encoded.len() - 1)?
            .optimize_ctx(&SESSION)?;
        assert!(sliced.is::<OnPair>());
        test_array_consistency(&sliced, &mut ctx);
        test_filter_conformance(&sliced, &mut ctx);
    }
    Ok(())
}

/// Take gathers token runs without decoding, retraining or copying the pair dictionary.
#[test]
fn test_onpair_take_shares_dict() -> vortex_error::VortexResult<()> {
    let input = take_input();
    let mut ctx = SESSION.create_execution_ctx();
    let arr = compress_onpair(&input.clone().into_array(), &mut ctx)?;
    let indices =
        PrimitiveArray::from_option_iter([Some(1999u32), None, Some(0), Some(7), Some(7)])
            .into_array();

    let taken = <OnPair as TakeExecute>::take(arr.as_view(), &indices, &mut ctx)?
        .expect("OnPair take must return Some");
    let typed = taken
        .try_downcast::<OnPair>()
        .map_err(|_| vortex_error::vortex_err!("take result was not OnPair"))?;
    assert_eq!(typed.dict_bytes().as_slice(), arr.dict_bytes().as_slice());
    assert_eq!(typed.dict_offsets().len(), arr.dict_offsets().len());

    let expected = input.into_array().take(indices)?;
    assert_arrays_eq!(typed.into_array(), expected, &mut ctx);
    Ok(())
}

/// The take kernel ignores null indices, so their values may be anything, even out of bounds.
#[rstest]
#[case::gather(300, 2_000, 1)]
#[case::prefix(1_500, 40, 1)]
#[case::scattered(1_500, 40, 47)]
#[case::decode_all(1_500, 2_000, 1)]
fn test_dict_over_onpair_null_indices_out_of_bounds(
    #[case] len: u32,
    #[case] range: u32,
    #[case] stride: u32,
) -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let input = take_input();
    let arr = compress_onpair(&input.clone().into_array(), &mut ctx)?;
    let valid = (0..len).map(|i| i % 3 != 0).collect::<Vec<_>>();
    let selected = (0..len).map(|i| (i % range) * stride);
    let values = selected
        .clone()
        .zip(&valid)
        .map(|(row, &valid)| if valid { row } else { u32::MAX })
        .collect::<BufferMut<u32>>();
    let indices = PrimitiveArray::new(values.freeze(), Validity::from_iter(valid.iter().copied()))
        .into_array();
    let dict = DictArray::try_new(indices, arr.into_array())?.into_array();

    let in_bounds = selected
        .zip(&valid)
        .map(|(row, &valid)| valid.then_some(row));
    let expected = input
        .into_array()
        .take(PrimitiveArray::from_option_iter(in_bounds).into_array())?;
    assert_arrays_eq!(dict, expected, &mut ctx);
    Ok(())
}

/// A periodic sample can see a single row even when the full take spans the dictionary.
#[test]
fn test_dict_over_onpair_with_periodic_indices() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let rows = 16_385u32;
    let input = VarBinArray::from_iter(
        (0..rows).map(|row| Some(format!("https://example.com/items/{row}"))),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let encoded = compress_onpair(&input, &mut ctx)?.into_array();

    for range in [41, rows] {
        let codes = PrimitiveArray::from_iter((0..rows).map(|i| {
            if i.is_multiple_of(16) {
                rows - 1
            } else {
                (i % range) * 151 % rows
            }
        }))
        .into_array();
        let dict = DictArray::try_new(codes.clone(), encoded.clone())?.into_array();
        assert_arrays_eq!(dict, input.take(codes)?, &mut ctx);
    }
    Ok(())
}

/// A dictionary whose values are OnPair takes through the kernel instead of decoding every value.
#[test]
fn test_dict_over_onpair_uses_take_kernel() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let values = take_input();
    let onpair = compress_onpair(&values.clone().into_array(), &mut ctx)?;
    let codes = PrimitiveArray::from_iter([3u16, 1500, 3, 42]).into_array();
    let dict = DictArray::try_new(codes.clone(), onpair.into_array())?.into_array();

    let expected = values.into_array().take(codes)?;
    assert_arrays_eq!(dict, expected, &mut ctx);
    Ok(())
}

/// A sparse dictionary over OnPair values appends through the take kernel, with null and repeated
/// codes, after the values already in the builder.
#[test]
fn test_sparse_dict_over_onpair_appends_to_builder() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = take_input();
    let onpair = compress_onpair(&values.clone().into_array(), &mut ctx)?;
    let codes =
        PrimitiveArray::from_option_iter([Some(1999u32), None, Some(0), Some(7), Some(1999)])
            .into_array();
    let dict = DictArray::try_new(codes.clone(), onpair.into_array())?.into_array();

    let mut builder =
        VarBinBuilder::<i32>::new_in(DType::Utf8(Nullability::Nullable), ctx.allocator());
    builder.append_value("prefix");
    dict.append_to_builder(&mut builder, &mut ctx)?;

    let mut expected =
        VarBinBuilder::<i32>::new_in(DType::Utf8(Nullability::Nullable), ctx.allocator());
    expected.append_value("prefix");
    values
        .into_array()
        .take(codes)?
        .append_to_builder(&mut expected, &mut ctx)?;
    assert_arrays_eq!(
        builder.finish_into_varbin(),
        expected.finish_into_varbin(),
        &mut ctx
    );
    Ok(())
}

/// Regression for #11420: the `onpair` crate grows the codes from empty, and the compressed array
/// must not keep the spare capacity of their last growth.
#[rstest::rstest]
#[case::str_len_64(64)]
#[case::str_len_80(80)]
#[case::str_len_160(160)]
fn codes_buffer_has_little_spare_capacity(
    #[case] str_len: usize,
) -> vortex_error::VortexResult<()> {
    let mut x: u64 = 1;
    let strings: Vec<String> = (0..8192)
        .map(|_| {
            (0..str_len / 16)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    format!("{x:016x}")
                })
                .collect()
        })
        .collect();
    let array = VarBinViewArray::from_iter_str(strings.iter().map(String::as_str)).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let onpair = compress_onpair(&array, &mut ctx)?;

    let codes = onpair
        .as_view()
        .codes()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .into_buffer::<u16>();
    drop(onpair);
    let codes = codes
        .try_into_mut()
        .map_err(|_| vortex_error::vortex_err!("codes buffer is still shared"))?;
    let spare = codes.capacity() - codes.len();
    assert!(
        spare <= codes.len() / 4,
        "{} codes have {spare} codes of spare capacity",
        codes.len()
    );
    Ok(())
}

fn draw_onpair_strings(tc: &TestCase, len: usize) -> Vec<String> {
    const PREFIXES: [&str; 6] = [
        "",
        "https://www.example.com/",
        "GET /api/v1/users/",
        "redis://cache-",
        "utf8_你好_",
        "a/b/c/",
    ];
    const SUFFIXES: [&str; 6] = [
        "",
        "profile HTTP/1.1",
        "products/42",
        ".svc.cluster.local:6379",
        "long_non_inlined_payload_segment_value",
        "x",
    ];
    (0..len)
        .map(|_| match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => String::new(),
            1 | 2 => format!(
                "{}{:04x}/{}",
                tc.draw(gs::sampled_from(&PREFIXES)),
                tc.draw(gs::integers::<u16>().max_value(31)),
                tc.draw(gs::sampled_from(&SUFFIXES)),
            ),
            _ => tc.draw(gs::sampled_from(&SUFFIXES)).to_owned(),
        })
        .collect()
}

#[hegel::test(test_cases = 40, print_blob = true)]
#[cfg_attr(miri, ignore)]
fn test_onpair_hegel_encoding_harness(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let len = if tc.draw(gs::integers::<u8>().max_value(4)) == 0 {
        tc.draw(gs::integers::<usize>().min_value(65).max_value(140))
    } else {
        tc.draw(gs::integers::<usize>().max_value(64))
    };
    let nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let is_binary = tc.draw(gs::booleans());
    let dtype = if is_binary {
        DType::Binary(nullability)
    } else {
        DType::Utf8(nullability)
    };
    let validity = draw_validity_for(&tc, nullability, len);
    let mask = validity
        .execute_mask(len, &mut ctx)
        .vortex_expect("validity mask");
    let strings = draw_onpair_strings(&tc, len);
    let canonical = VarBinViewArray::from_iter(
        strings
            .iter()
            .enumerate()
            .map(|(i, s)| mask.value(i).then_some(s.as_bytes())),
        dtype,
    )
    .into_array();
    let encoded =
        onpair_compress(&canonical, DEFAULT_CONFIG, &mut ctx).vortex_expect("onpair_compress");

    check_encoding_roundtrip_and_ops(
        &tc,
        &encoded,
        &canonical,
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
    .vortex_expect("OnPair harness check");
}

/// Dense repeated `Dict(codes, OnPair)` takes across nullable/sliced/repeated codes (#10422).
#[hegel::test(test_cases = 40, print_blob = true)]
#[cfg_attr(miri, ignore)]
fn test_onpair_dict_dense_repeated_takes(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    // Draw >= 1024 values (MIN_GATHER_LEN) most of the time so OnPair's specialized TakeExecute
    // kernel (both `take_referenced` for dense repeated takes and `take_token_runs`) is exercised.
    let large = tc.draw(gs::integers::<u8>().max_value(3)) != 0;
    let raw_len = if large {
        tc.draw(gs::integers::<usize>().min_value(1024).max_value(1152))
    } else {
        tc.draw(gs::integers::<usize>().min_value(1).max_value(48))
    };
    let val_nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let val_validity = draw_validity_for(&tc, val_nullability, raw_len);
    let val_mask = val_validity
        .execute_mask(raw_len, &mut ctx)
        .vortex_expect("values mask");
    let pool_len = raw_len.min(32);
    let pool = draw_onpair_strings(&tc, pool_len);
    let strings: Vec<String> = (0..raw_len)
        .map(|i| {
            let base = &pool[i % pool_len];
            if i < pool_len {
                base.clone()
            } else {
                format!("{base}_{i:04x}")
            }
        })
        .collect();
    let canonical_raw = VarBinViewArray::from_iter(
        strings
            .iter()
            .enumerate()
            .map(|(i, s)| val_mask.value(i).then_some(s.as_bytes())),
        DType::Utf8(val_nullability),
    )
    .into_array();
    let encoded_raw =
        onpair_compress(&canonical_raw, DEFAULT_CONFIG, &mut ctx).vortex_expect("onpair_compress");

    let (encoded_vals, canonical_vals) = if raw_len > 1 && tc.draw(gs::booleans()) {
        let min_slice = if large { 1024 } else { 1 };
        let max_start = raw_len - min_slice;
        let start = tc.draw(gs::integers::<usize>().max_value(max_start));
        let end = tc.draw(
            gs::integers::<usize>()
                .min_value(start + min_slice)
                .max_value(raw_len),
        );
        (
            encoded_raw
                .slice(start..end)
                .vortex_expect("slice onpair")
                .optimize_ctx(&SESSION)
                .vortex_expect("optimize slice"),
            canonical_raw
                .slice(start..end)
                .vortex_expect("slice canonical"),
        )
    } else {
        (encoded_raw, canonical_raw)
    };

    let vals_len = canonical_vals.len();
    // Draw dense repeated codes (>= vals_len / 4 when large) so take_referenced is hit.
    let codes_len = if large {
        tc.draw(
            gs::integers::<usize>()
                .min_value(vals_len / 4)
                .max_value(vals_len + 128),
        )
    } else {
        tc.draw(gs::integers::<usize>().max_value(160))
    };
    let code_width = tc.draw(gs::integers::<u8>().max_value(3));
    let max_code = if code_width == 0 {
        u16::try_from((vals_len - 1).min(usize::from(u8::MAX))).vortex_expect("fits u16")
    } else {
        u16::try_from(vals_len - 1).vortex_expect("fits u16")
    };
    // Pick a small set of hot indices to guarantee heavy repetition while keeping draws small.
    let hot_count = tc.draw(gs::integers::<usize>().min_value(1).max_value(16));
    let hot_indices: Vec<u16> = tc.draw(
        gs::vecs(gs::integers::<u16>().max_value(max_code))
            .min_size(hot_count)
            .max_size(hot_count),
    );
    let raw_codes: Vec<u16> = (0..codes_len)
        .map(|i| hot_indices[(i.wrapping_mul(7).wrapping_add(i / hot_count)) % hot_count])
        .collect();
    let codes_nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let codes_validity = draw_validity_for(&tc, codes_nullability, codes_len);
    let codes = match code_width {
        0 => PrimitiveArray::new(
            Buffer::from_iter(
                raw_codes
                    .iter()
                    .map(|&c| u8::try_from(c).vortex_expect("u8")),
            ),
            codes_validity,
        )
        .into_array(),
        1 => PrimitiveArray::new(Buffer::from(raw_codes), codes_validity).into_array(),
        2 => PrimitiveArray::new(
            Buffer::from_iter(raw_codes.iter().map(|&c| u32::from(c))),
            codes_validity,
        )
        .into_array(),
        _ => PrimitiveArray::new(
            Buffer::from_iter(raw_codes.iter().map(|&c| u64::from(c))),
            codes_validity,
        )
        .into_array(),
    };

    let expected = canonical_vals
        .take(codes.clone())
        .vortex_expect("canonical take");

    // Directly exercise OnPair's TakeExecute kernel on the >= 1024-row specialized path.
    if vals_len >= 1024
        && let Some(onpair_view) = encoded_vals.as_opt::<OnPair>()
        && let Some(taken) = <OnPair as TakeExecute>::take(onpair_view, &codes, &mut ctx)
            .vortex_expect("onpair take kernel")
    {
        assert_arrays_eq!(taken, &expected, &mut ctx);
    }

    let dict = DictArray::try_new(codes, encoded_vals)
        .vortex_expect("dict onpair")
        .into_array();

    let (dict, expected) = if codes_len > 0 && tc.draw(gs::booleans()) {
        let a = tc.draw(gs::integers::<usize>().max_value(codes_len));
        let b = tc.draw(gs::integers::<usize>().max_value(codes_len));
        let range = a.min(b)..a.max(b);
        (
            dict.slice(range.clone()).vortex_expect("slice dict"),
            expected.slice(range).vortex_expect("slice expected"),
        )
    } else {
        (dict, expected)
    };

    assert_arrays_eq!(&dict, &expected, &mut ctx);
    let optimized = dict.optimize_ctx(&SESSION).vortex_expect("optimize dict");
    assert_arrays_eq!(&optimized, &expected, &mut ctx);
    if !optimized.is_empty() {
        let probe = tc.draw(gs::integers::<usize>().max_value(optimized.len() - 1));
        assert_eq!(
            optimized
                .execute_scalar(probe, &mut ctx)
                .vortex_expect("probe dict"),
            expected
                .execute_scalar(probe, &mut ctx)
                .vortex_expect("probe expected"),
        );
    }
}
