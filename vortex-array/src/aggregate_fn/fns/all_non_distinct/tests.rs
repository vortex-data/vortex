// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::AllNonDistinct;
use super::all_non_distinct;
use super::variant_scalars_equal;
use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::Accumulator;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::EmptyOptions;
use crate::arrays::BoolArray;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListViewArray;
use crate::arrays::NullArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::UnionArray;
use crate::arrays::VariantArray;
use crate::arrays::WidenArray;
use crate::builders::builder_with_capacity_in;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldNames;
use crate::dtype::MapDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ForeignExtDType;
use crate::scalar::Scalar;
use crate::scalar::tests::hegel::draw_scalar;
use crate::scalar::tests::hegel::draw_scalar_dtype;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Baseline oracle: compare two arrays element-wise using `execute_scalar`.
fn scalar_baseline(a: &ArrayRef, b: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        if a.execute_scalar(i, ctx)? != b.execute_scalar(i, ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn assert_matches_baseline(a: &ArrayRef, b: &ArrayRef) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let expected = scalar_baseline(a, b, &mut ctx)?;
    let actual = all_non_distinct(a, b, &mut ctx)?;
    assert_eq!(
        actual, expected,
        "all_non_distinct disagrees with scalar baseline for:\n  a: {a:?}\n  b: {b:?}"
    );
    Ok(())
}

fn pair_dtype(elem: &DType, nullability: Nullability) -> DType {
    DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![elem.clone(), elem.clone()],
        ),
        nullability,
    )
}

fn const_pair(lhs: Scalar, rhs: Scalar, len: usize) -> ArrayRef {
    let dt = pair_dtype(lhs.dtype(), Nullability::NonNullable);
    ConstantArray::new(Scalar::struct_(dt, [lhs, rhs]), len).into_array()
}

fn accumulate_all_non_distinct(batches: &[ArrayRef]) -> VortexResult<bool> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut acc = Accumulator::try_new(AllNonDistinct, EmptyOptions, batches[0].dtype().clone())?;
    for batch in batches {
        acc.accumulate(batch, &mut ctx)?;
    }
    Ok(acc.finish()?.as_bool().value().unwrap_or(false))
}

fn build_array(dtype: &DType, scalars: &[Scalar], ctx: &ExecutionCtx) -> VortexResult<ArrayRef> {
    let mut builder = builder_with_capacity_in(dtype, scalars.len(), ctx.allocator());
    for s in scalars {
        builder.append_scalar(s)?;
    }
    Ok(builder.finish())
}

/// Randomly wraps an array as canonical, sliced, chunked (with arbitrary boundaries and empty
/// chunks), or constant (when uniform).
fn wrap_array(
    tc: &TestCase,
    dtype: &DType,
    scalars: &[Scalar],
    ctx: &ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => build_array(dtype, scalars, ctx),
        1 => {
            let prefix = tc.draw(gs::integers::<usize>().max_value(3));
            let suffix = tc.draw(gs::integers::<usize>().max_value(3));
            let mut padded = Vec::with_capacity(prefix + scalars.len() + suffix);
            padded.extend((0..prefix).map(|_| draw_scalar(tc, dtype)));
            padded.extend_from_slice(scalars);
            padded.extend((0..suffix).map(|_| draw_scalar(tc, dtype)));
            build_array(dtype, &padded, ctx)?.slice(prefix..prefix + scalars.len())
        }
        2 => {
            let mut chunks = Vec::new();
            let mut pos = 0;
            while pos < scalars.len() {
                if tc.draw(gs::integers::<u8>().max_value(4)) == 0 {
                    chunks.push(build_array(dtype, &[], ctx)?);
                }
                let take = tc.draw(
                    gs::integers::<usize>()
                        .min_value(1)
                        .max_value(scalars.len() - pos),
                );
                chunks.push(build_array(dtype, &scalars[pos..pos + take], ctx)?);
                pos += take;
            }
            Ok(ChunkedArray::try_new(chunks, dtype.clone())?.into_array())
        }
        _ => match scalars.first() {
            Some(first) if scalars.iter().all(|s| s == first) => {
                Ok(ConstantArray::new(first.clone(), scalars.len()).into_array())
            }
            _ => build_array(dtype, scalars, ctx),
        },
    }
}

#[hegel::test(test_cases = 200)]
fn hegel_all_non_distinct_matches_scalar_baseline(tc: TestCase) {
    let depth = tc.draw(gs::integers::<u8>().max_value(2));
    let dtype = draw_scalar_dtype(&tc, depth, false);
    let len = tc.draw(gs::integers::<usize>().max_value(10));
    let ctx = SESSION.create_execution_ctx();

    let scalars_a: Vec<Scalar> = (0..len).map(|_| draw_scalar(&tc, &dtype)).collect();
    let scalars_b: Vec<Scalar> = match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => scalars_a.clone(),
        1 if len > 0 => {
            let mut mutated = scalars_a.clone();
            let idx = tc.draw(gs::integers::<usize>().max_value(len - 1));
            mutated[idx] = draw_scalar(&tc, &dtype);
            mutated
        }
        2 if len > 0 => vec![draw_scalar(&tc, &dtype); len],
        _ => (0..len).map(|_| draw_scalar(&tc, &dtype)).collect(),
    };

    let a = wrap_array(&tc, &dtype, &scalars_a, &ctx).vortex_expect("build a");
    let b = wrap_array(&tc, &dtype, &scalars_b, &ctx).vortex_expect("build b");
    assert_matches_baseline(&a, &b).vortex_expect("differential check");
}

#[hegel::test(test_cases = 100)]
fn hegel_nullable_garbage_under_nulls_ignored(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
    let valid: Vec<bool> = (0..len).map(|_| tc.draw(gs::booleans())).collect();
    let validity = Validity::from_iter(valid.iter().copied());
    let mut ctx = SESSION.create_execution_ctx();

    let draw_i32_pair = |count_per_row: usize| -> (Vec<i32>, Vec<i32>) {
        let mut a = Vec::with_capacity(len * count_per_row);
        let mut b = Vec::with_capacity(len * count_per_row);
        for &v in &valid {
            for _ in 0..count_per_row {
                let x = tc.draw(gs::integers::<i32>().min_value(-9999).max_value(9999));
                a.push(x);
                b.push(if v {
                    x
                } else {
                    tc.draw(gs::integers::<i32>().min_value(-9999).max_value(9999))
                });
            }
        }
        (a, b)
    };

    let [a, b]: [ArrayRef; 2] = match tc.draw(gs::integers::<u8>().max_value(5)) {
        0 => {
            let (va, vb) = draw_i32_pair(1);
            [va, vb].map(|v| PrimitiveArray::new(Buffer::from(v), validity.clone()).into_array())
        }
        1 => {
            let (mut bool_a, mut bool_b) = (Vec::with_capacity(len), Vec::with_capacity(len));
            for &v in &valid {
                let x = tc.draw(gs::booleans());
                bool_a.push(x);
                bool_b.push(if v { x } else { tc.draw(gs::booleans()) });
            }
            [bool_a, bool_b]
                .map(|v| BoolArray::new(BitBuffer::from_iter(v), validity.clone()).into_array())
        }
        2 => {
            let (va, vb) = draw_i32_pair(1);
            let dt = DecimalDType::new(5, 2);
            [va, vb].map(|v| {
                DecimalArray::new(Buffer::from(v), dt, validity.clone(), &mut ctx).into_array()
            })
        }
        3 => {
            let (va, vb) = draw_i32_pair(1);
            [va, vb].map(|v| {
                StructArray::try_new(
                    FieldNames::from(["x"]),
                    vec![PrimitiveArray::from_iter(v).into_array()],
                    len,
                    validity.clone(),
                )
                .vortex_expect("struct")
                .into_array()
            })
        }
        4 => {
            let (va, vb) = draw_i32_pair(2);
            [va, vb].map(|v| {
                FixedSizeListArray::try_new(
                    PrimitiveArray::from_iter(v).into_array(),
                    2,
                    validity.clone(),
                    len,
                )
                .vortex_expect("fsl")
                .into_array()
            })
        }
        _ => {
            let (va, vb) = draw_i32_pair(2);
            let offsets_a: Vec<u32> = (0..len)
                .map(|i| u32::try_from(i * 2).vortex_expect("small len"))
                .collect();
            let sizes_a: Vec<u32> = vec![2; len];
            // Null rows can also carry different offsets/sizes pointing to garbage elements.
            let mut offsets_b = offsets_a.clone();
            let mut sizes_b = sizes_a.clone();
            for (i, &v) in valid.iter().enumerate() {
                if !v {
                    offsets_b[i] = 0;
                    sizes_b[i] = tc.draw(gs::integers::<u32>().max_value(2));
                }
            }
            [
                ListViewArray::try_new(
                    PrimitiveArray::from_iter(va).into_array(),
                    PrimitiveArray::from_iter(offsets_a).into_array(),
                    PrimitiveArray::from_iter(sizes_a).into_array(),
                    validity.clone(),
                    &mut ctx,
                )
                .vortex_expect("listview a")
                .into_array(),
                ListViewArray::try_new(
                    PrimitiveArray::from_iter(vb).into_array(),
                    PrimitiveArray::from_iter(offsets_b).into_array(),
                    PrimitiveArray::from_iter(sizes_b).into_array(),
                    validity,
                    &mut ctx,
                )
                .vortex_expect("listview b")
                .into_array(),
            ]
        }
    };

    assert!(all_non_distinct(&a, &b, &mut ctx).vortex_expect("all_non_distinct"));
    assert_matches_baseline(&a, &b).vortex_expect("baseline match");
}

// ─── Focused Corner Cases ────────────────────────────────────────────────────

#[rstest]
#[case::signed_zeros(-0.0f64, 0.0f64, false)]
#[case::canonical_nan(f64::NAN, f64::NAN, true)]
#[case::same_nan_payload(
    f64::from_bits(0x7ff8_0000_0000_0001),
    f64::from_bits(0x7ff8_0000_0000_0001),
    true
)]
#[case::nan_distinct_payloads(
    f64::from_bits(0x7ff8_0000_0000_0001),
    f64::from_bits(0x7ff8_0000_0000_0002),
    false
)]
#[case::neg_nan_vs_pos_nan(
    f64::from_bits(0xfff8_0000_0000_0000),
    f64::from_bits(0x7ff8_0000_0000_0000),
    false
)]
fn float_bit_equality_and_nan_payloads(
    #[case] lhs: f64,
    #[case] rhs: f64,
    #[case] expected: bool,
) -> VortexResult<()> {
    let (a, b) = (buffer![lhs].into_array(), buffer![rhs].into_array());
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)?;
    assert_eq!(
        accumulate_all_non_distinct(&[const_pair(Scalar::from(lhs), Scalar::from(rhs), 3)])?,
        expected
    );
    Ok(())
}

#[test]
fn empty_mismatched_widened_decimal_and_list_offsets() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let empty_null = NullArray::new(0).into_array();
    assert!(all_non_distinct(&empty_null, &empty_null, &mut ctx)?);
    let empty_chunked = ChunkedArray::try_new(
        vec![],
        DType::Primitive(PType::I32, Nullability::NonNullable),
    )?
    .into_array();
    assert!(all_non_distinct(&empty_chunked, &empty_chunked, &mut ctx)?);

    // Mismatched lengths and dtypes return errors.
    let a = buffer![1i32, 2].into_array();
    assert!(all_non_distinct(&a, &buffer![1i32].into_array(), &mut ctx).is_err());
    assert!(all_non_distinct(&a, &buffer![1i64, 2].into_array(), &mut ctx).is_err());

    // Widened narrow DecimalArray matches canonical DecimalArray.
    let canonical = DecimalArray::from_iter([1i16, 2, 3], DecimalDType::new(3, 0)).into_array();
    let narrow = DecimalArray::from_iter([1i8, 2, 3], DecimalDType::new(2, 0));
    let widened = WidenArray::try_new(narrow.into_array(), canonical.dtype().clone())?.into_array();
    assert_matches_baseline(&canonical, &widened)?;

    // ListView arrays with different offset/size ptypes (u8 vs i16) compare equal.
    let elems = buffer![1i32, 2, 3, 4].into_array();
    let lv_u8 = ListViewArray::try_new(
        elems.clone(),
        buffer![0u8, 2].into_array(),
        buffer![2u8, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let lv_i16 = ListViewArray::try_new(
        elems,
        buffer![0i16, 2].into_array(),
        buffer![2i16, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&lv_u8, &lv_i16)
}

#[test]
fn accumulator_constant_struct_saturation_and_nested_nulls() -> VortexResult<()> {
    let eq = const_pair(Scalar::from(1i32), Scalar::from(1i32), 2);
    let ne = const_pair(Scalar::from(1i32), Scalar::from(2i32), 2);
    assert!(accumulate_all_non_distinct(&[const_pair(
        Scalar::from(1i32),
        Scalar::from(2i32),
        0
    )])?);
    assert!(!accumulate_all_non_distinct(&[eq.clone(), ne, eq])?);

    let outer_null = ConstantArray::new(
        Scalar::null(pair_dtype(
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            Nullability::Nullable,
        )),
        4,
    )
    .into_array();
    assert!(accumulate_all_non_distinct(&[outer_null])?);

    // Null nested struct is distinct from non-null struct with null field.
    let inner_field = DType::Primitive(PType::I32, Nullability::Nullable);
    let inner_dt = DType::struct_([("x", inner_field.clone())], Nullability::Nullable);
    let null_s = Scalar::null(inner_dt.clone());
    let of_null = Scalar::struct_(inner_dt, [Scalar::null(inner_field)]);
    assert!(!accumulate_all_non_distinct(&[const_pair(
        null_s.clone(),
        of_null.clone(),
        3
    )])?);
    assert!(accumulate_all_non_distinct(&[const_pair(
        null_s.clone(),
        null_s,
        3
    )])?);
    assert!(accumulate_all_non_distinct(&[const_pair(
        of_null.clone(),
        of_null,
        3
    )])?);
    Ok(())
}

#[test]
fn union_constant_fields_and_shared_null_inactive_payload() -> VortexResult<()> {
    let variants = UnionVariants::try_new(
        FieldNames::from(["int", "text"]),
        vec![
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::NonNullable),
        ],
        vec![5, 9],
    )?;
    let i10 = Scalar::union(
        variants.clone(),
        5,
        Scalar::from(10i32),
        Nullability::NonNullable,
    )?;
    let i30 = Scalar::union(
        variants.clone(),
        5,
        Scalar::from(30i32),
        Nullability::NonNullable,
    )?;
    let ta = Scalar::union(variants, 9, Scalar::from("a"), Nullability::NonNullable)?;

    assert!(accumulate_all_non_distinct(&[const_pair(
        i10.clone(),
        i10.clone(),
        3
    )])?);
    assert!(!accumulate_all_non_distinct(&[const_pair(
        i10.clone(),
        i30,
        3
    )])?);
    assert!(!accumulate_all_non_distinct(&[const_pair(i10, ta, 3)])?);

    // Shared outer null in UnionArray ignores differing inactive child payloads.
    let single = UnionVariants::try_new(
        FieldNames::from(["int"]),
        vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
        vec![0],
    )?;
    let null_ids = PrimitiveArray::new(buffer![0u8], Validity::from_iter([false])).into_array();
    let [lhs, rhs] = [10i32, 20].map(|v| {
        UnionArray::try_new(
            null_ids.clone(),
            single.clone(),
            vec![buffer![v].into_array()],
        )
        .vortex_expect("union")
        .into_array()
    });
    let batch = StructArray::try_new(
        FieldNames::from(["lhs", "rhs"]),
        vec![lhs, rhs],
        1,
        Validity::NonNullable,
    )?
    .into_array();
    assert!(accumulate_all_non_distinct(&[batch])?);
    Ok(())
}

#[test]
fn variant_reordered_fields_repeated_names_map_and_ext_storage() -> VortexResult<()> {
    let lhs_obj = DType::struct_(
        [
            ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ("b", DType::Utf8(Nullability::NonNullable)),
        ],
        Nullability::NonNullable,
    );
    let rhs_obj = DType::struct_(
        [
            ("b", DType::Utf8(Nullability::NonNullable)),
            ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
        ],
        Nullability::NonNullable,
    );
    let lhs_v = Scalar::variant(Scalar::struct_(
        lhs_obj,
        [Scalar::from(1i32), Scalar::from("x")],
    ));
    let rhs_eq = Scalar::variant(Scalar::struct_(
        rhs_obj.clone(),
        [Scalar::from("x"), Scalar::from(1i32)],
    ));
    let rhs_ne = Scalar::variant(Scalar::struct_(
        rhs_obj,
        [Scalar::from("y"), Scalar::from(1i32)],
    ));
    assert!(variant_scalars_equal(&lhs_v, &rhs_eq));
    assert!(!variant_scalars_equal(&lhs_v, &rhs_ne));

    // Repeated field names compare positionally per name occurrence.
    let dup_dt = DType::Struct(
        StructFields::new(
            FieldNames::from(["a", "a"]),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let [d12, d21, d11] = [(1, 2), (2, 1), (1, 1)].map(|(x, y)| {
        Scalar::variant(Scalar::struct_(
            dup_dt.clone(),
            [Scalar::from(x), Scalar::from(y)],
        ))
    });
    assert!(variant_scalars_equal(&d12, &d12));
    assert!(!variant_scalars_equal(&d11, &d12));
    assert!(!variant_scalars_equal(&d12, &d21));

    // Direct VariantArray comparison + Constant/Canonical parity across Variant, Map, and Extension.
    let mut ctx = SESSION.create_execution_ctx();
    let [v_lhs, v_eq, v_ne] = [&lhs_v, &rhs_eq, &rhs_ne].map(|s| {
        VariantArray::try_new(ConstantArray::new(s.clone(), 2).into_array(), None)
            .vortex_expect("variant")
            .into_array()
    });
    assert!(all_non_distinct(&v_lhs, &v_eq, &mut ctx)?);
    assert!(!all_non_distinct(&v_lhs, &v_ne, &mut ctx)?);

    let mut check = |lhs: Scalar, eq: Scalar, ne: Scalar| -> VortexResult<()> {
        let c_eq = const_pair(lhs.clone(), eq, 2);
        let c_ne = const_pair(lhs, ne, 2);
        let k_eq = c_eq.clone().execute::<Canonical>(&mut ctx)?.into_array();
        let k_ne = c_ne.clone().execute::<Canonical>(&mut ctx)?.into_array();
        assert!(accumulate_all_non_distinct(&[c_eq])?);
        assert!(accumulate_all_non_distinct(&[k_eq])?);
        assert!(!accumulate_all_non_distinct(&[c_ne])?);
        assert!(!accumulate_all_non_distinct(&[k_ne])?);
        Ok(())
    };

    check(lhs_v.clone(), rhs_eq.clone(), rhs_ne.clone())?;

    let map_dt = DType::Map(
        MapDType::try_new(
            DType::Utf8(Nullability::NonNullable),
            DType::Variant(Nullability::NonNullable),
            false,
        )?,
        Nullability::NonNullable,
    );
    check(
        Scalar::map(map_dt.clone(), [(Scalar::from("k"), lhs_v.clone())]),
        Scalar::map(map_dt.clone(), [(Scalar::from("k"), rhs_eq.clone())]),
        Scalar::map(map_dt, [(Scalar::from("k"), rhs_ne.clone())]),
    )?;

    static ID: CachedId = CachedId::new("test.variant_ext");
    let ext_dt =
        ForeignExtDType::from_parts(*ID, Vec::new(), DType::Variant(Nullability::NonNullable))?;
    check(
        Scalar::extension_ref(ext_dt.clone(), lhs_v),
        Scalar::extension_ref(ext_dt.clone(), rhs_eq),
        Scalar::extension_ref(ext_dt, rhs_ne),
    )
}

#[test]
fn list_different_lengths_same_flattened_elements() -> VortexResult<()> {
    // Equal flattened elements [1, 2, 3] partitioned differently across rows on the non-zero-copy
    // ListView path (out-of-order / overlapping offsets): [[1, 2], [3]] vs [[1], [2, 3]].
    let mut ctx = SESSION.create_execution_ctx();
    let elems = buffer![1i32, 2, 3].into_array();
    let lhs = ListViewArray::try_new(
        elems.clone(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 1].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let rhs = ListViewArray::try_new(
        elems.clone(),
        buffer![0u32, 1].into_array(),
        buffer![1u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert!(!all_non_distinct(&lhs, &rhs, &mut ctx)?);
    assert_matches_baseline(&lhs, &rhs)?;

    // Non-zero-copy out-of-order offsets sharing the same backing elements: [[3], [1, 2]] vs [[2, 3], [1]].
    let ooo_lhs = ListViewArray::try_new(
        elems.clone(),
        buffer![2u32, 0].into_array(),
        buffer![1u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let ooo_rhs = ListViewArray::try_new(
        elems,
        buffer![1u32, 0].into_array(),
        buffer![2u32, 1].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert!(!all_non_distinct(&ooo_lhs, &ooo_rhs, &mut ctx)?);
    assert_matches_baseline(&ooo_lhs, &ooo_rhs)?;
    Ok(())
}

#[test]
fn test_all_non_distinct_long_array_mismatch_at_last_row() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let base: Vec<i32> = (0..1000).collect();
    let mut diff = base.clone();
    diff[999] = -1;

    let lhs = PrimitiveArray::from_iter(base.clone()).into_array();
    let eq_rhs = PrimitiveArray::from_iter(base).into_array();
    let ne_rhs = PrimitiveArray::from_iter(diff).into_array();

    assert!(all_non_distinct(&lhs, &eq_rhs, &mut ctx)?);
    assert!(!all_non_distinct(&lhs, &ne_rhs, &mut ctx)?);
    assert_matches_baseline(&lhs, &ne_rhs)?;
    Ok(())
}
