// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use hegel::TestCase;
use hegel::generators as gs;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::Patched;
use crate::arrays::PatchedArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::dict::TakeExecute;
use crate::arrays::filter::FilterKernel;
use crate::arrays::slice::SliceKernel;
use crate::assert_arrays_eq;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::patches::Patches;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::fill_null::FillNullReduce;
use crate::scalar_fn::builtin::mask::MaskKernel;
use crate::scalar_fn::builtin::not::NotReduce;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::validity::Validity;

struct Fixture {
    array: PatchedArray,
    expected: Vec<Option<i32>>,
    edge: usize,
}

fn fixture(tc: &TestCase, ctx: &mut ExecutionCtx) -> VortexResult<Fixture> {
    let boundary = if tc.draw(gs::booleans()) { 65536 } else { 1024 };
    let len = boundary + 1025;
    let pivot = tc.draw(gs::integers::<usize>().max_value(len - 1));
    let mut positions = tc.draw(gs::vecs(gs::integers::<usize>().max_value(len - 1)).max_size(30));
    positions.extend([
        0,
        1,
        1023,
        1024,
        boundary - 1,
        boundary,
        boundary + 1,
        pivot,
        len - 1,
    ]);
    positions.sort_unstable();
    positions.dedup();
    let mut rows: Vec<_> = (0..len)
        .map(|i| (i % 5 != 0).then_some(i32::try_from(i % 11).unwrap()))
        .collect();
    let base = PrimitiveArray::from_option_iter(rows.iter().copied()).into_array();
    let values: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let value = (i % 3 != 0).then_some(17);
            rows[row] = value;
            value
        })
        .collect();
    let patches = Patches::new(
        len,
        0,
        PrimitiveArray::from_iter(positions.iter().map(|&i| u32::try_from(i).unwrap()))
            .into_array(),
        PrimitiveArray::from_option_iter(values).into_array(),
        None,
        ctx,
    )?;
    let a = Patched::from_array_and_patches(base, &patches, ctx)?;
    let start = tc.draw(gs::integers::<usize>().max_value(boundary - 1));
    let end = tc.draw(
        gs::integers::<usize>()
            .min_value(boundary + 2)
            .max_value(len),
    );
    let sliced = <Patched as SliceKernel>::slice(a.as_view(), start..end, ctx)?.unwrap();
    assert_arrays_eq!(
        sliced,
        PrimitiveArray::from_option_iter(rows[start..end].iter().copied()),
        ctx
    );
    let nested_start = tc.draw(gs::integers::<usize>().min_value(start).max_value(boundary));
    let nested = <Patched as SliceKernel>::slice(
        sliced.as_::<Patched>(),
        nested_start - start..end - start,
        ctx,
    )?
    .unwrap();
    let expected = &rows[nested_start..end];
    Ok(Fixture {
        array: nested.downcast::<Patched>(),
        expected: expected.to_vec(),
        edge: boundary - nested_start,
    })
}

#[vortex_hegel::test]
fn nested_slice(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let f = fixture(&tc, &mut ctx).unwrap();
    assert_arrays_eq!(
        f.array,
        PrimitiveArray::from_option_iter(f.expected.iter().copied()),
        &mut ctx
    );
    let lo = tc.draw(gs::integers::<usize>().max_value(f.expected.len()));
    let hi = tc.draw(
        gs::integers::<usize>()
            .min_value(lo)
            .max_value(f.expected.len()),
    );
    let sub = <Patched as SliceKernel>::slice(f.array.as_view(), lo..hi, &mut ctx)
        .unwrap()
        .unwrap();
    assert_arrays_eq!(
        sub,
        PrimitiveArray::from_option_iter(f.expected[lo..hi].iter().copied()),
        &mut ctx
    );
}

#[vortex_hegel::test]
fn scalar_lookup(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let f = fixture(&tc, &mut ctx).unwrap();
    let dense = PrimitiveArray::from_option_iter(f.expected.iter().copied());
    for row in [
        tc.draw(gs::integers::<usize>().max_value(f.expected.len() - 1)),
        f.edge,
        f.edge + 1,
    ] {
        assert_eq!(
            f.array.execute_scalar(row, &mut ctx).unwrap(),
            dense.execute_scalar(row, &mut ctx).unwrap()
        );
    }
}

#[vortex_hegel::test]
fn replacement_validity(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let f = fixture(&tc, &mut ctx).unwrap();
    assert_eq!(
        f.array
            .validity()
            .unwrap()
            .execute_mask(f.array.len(), &mut ctx)
            .unwrap(),
        Mask::from_iter(f.expected.iter().map(Option::is_some))
    );
}

#[vortex_hegel::test]
fn take(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array,
        expected,
        edge,
    } = fixture(&tc, &mut ctx).unwrap();
    let mut take = tc
        .draw(gs::vecs(gs::integers::<usize>().max_value(expected.len() - 1)).max_size(24))
        .into_iter()
        .map(Some)
        .collect::<Vec<_>>();
    take.extend([
        Some(edge + 1),
        None,
        Some(edge),
        Some(0),
        Some(edge),
        Some(expected.len() - 1),
    ]);
    let indices =
        PrimitiveArray::from_option_iter(take.iter().map(|i| i.map(|x| u32::try_from(x).unwrap())))
            .into_array();
    let taken = <Patched as TakeExecute>::take(array.as_view(), &indices, &mut ctx)
        .unwrap()
        .unwrap();
    assert_arrays_eq!(
        taken,
        PrimitiveArray::from_option_iter(take.iter().map(|i| i.and_then(|i| expected[i]))),
        &mut ctx
    );
}

#[vortex_hegel::test]
fn filter(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array, expected, ..
    } = fixture(&tc, &mut ctx).unwrap();
    let stride = tc.draw(gs::integers::<usize>().min_value(1).max_value(17));
    let mask = Mask::from_iter((0..expected.len()).map(|i| i % stride == 0));
    let filtered = <Patched as FilterKernel>::filter(array.as_view(), &mask, &mut ctx)
        .unwrap()
        .unwrap();
    assert_arrays_eq!(
        filtered,
        PrimitiveArray::from_option_iter(expected.iter().step_by(stride).copied()),
        &mut ctx
    );
}

#[vortex_hegel::test]
fn compare(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array, expected, ..
    } = fixture(&tc, &mut ctx).unwrap();
    let compared = <Patched as CompareKernel>::compare(
        array.as_view(),
        &ConstantArray::new(17i32, expected.len()).into_array(),
        CompareOperator::Eq,
        &mut ctx,
    )
    .unwrap()
    .unwrap();
    assert_arrays_eq!(
        compared,
        BoolArray::from_iter(expected.iter().map(|v| v.map(|v| v == 17))),
        &mut ctx
    );
}

/// Asserts that an operation pushed into Patched fails or succeeds with the canonical result.
fn assert_same_outcome(
    actual: VortexResult<ArrayRef>,
    expected: VortexResult<ArrayRef>,
    ctx: &mut ExecutionCtx,
) {
    let actual = actual.and_then(|a| a.execute::<Canonical>(ctx));
    let expected = expected.and_then(|a| a.execute::<Canonical>(ctx));
    match (actual, expected) {
        (Ok(actual), Ok(expected)) => {
            assert_arrays_eq!(actual.into_array(), expected.into_array(), ctx)
        }
        (Err(_), Err(_)) => {}
        (actual, expected) => panic!("outcomes differ: {actual:?} != {expected:?}"),
    }
}

#[hegel::test]
fn cast(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array, expected, ..
    } = fixture(&tc, &mut ctx).unwrap();
    let dense = PrimitiveArray::from_option_iter(expected.iter().copied()).into_array();
    for (ptype, nullability, pushed) in [
        (PType::I64, Nullability::Nullable, true),
        (PType::F64, Nullability::Nullable, true),
        // `inner` has nulls, and narrowing can reject values: both are left to the canonical cast.
        (PType::I32, Nullability::NonNullable, false),
        (PType::U8, Nullability::Nullable, false),
    ] {
        let target = DType::Primitive(ptype, nullability);
        let cast = <Patched as CastReduce>::cast(array.as_view(), &target).unwrap();
        assert_eq!(cast.is_some(), pushed, "{target}");
        let cast = cast.map_or_else(|| array.clone().into_array().cast(target.clone()), Ok);
        assert_same_outcome(cast, dense.cast(target), &mut ctx);
    }
}

#[test]
fn cast_ignores_patched_inner_rows() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    // The patched rows of `inner` hold a null and a value out of the target range.
    let inner = PrimitiveArray::from_option_iter([Some(1000i32), None, Some(3)]).into_array();
    let patches = Patches::new(
        3,
        0,
        buffer![0u32, 1].into_array(),
        buffer![5i32, 6].into_array(),
        None,
        &mut ctx,
    )?;
    let array = Patched::from_array_and_patches(inner, &patches, &mut ctx)?;
    let target = DType::Primitive(PType::U8, Nullability::NonNullable);
    assert!(<Patched as CastReduce>::cast(array.as_view(), &target)?.is_none());
    assert_arrays_eq!(
        array.into_array().cast(target)?,
        PrimitiveArray::from_iter([5u8, 6, 3]),
        &mut ctx
    );

    // A null patch value reaches a row, so the pushed cast must reject it.
    let inner = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::AllValid).into_array();
    let patches = Patches::new(
        3,
        0,
        buffer![1u32].into_array(),
        PrimitiveArray::from_option_iter([None::<i32>]).into_array(),
        None,
        &mut ctx,
    )?;
    let array = Patched::from_array_and_patches(inner, &patches, &mut ctx)?;
    let target = DType::Primitive(PType::I64, Nullability::NonNullable);
    let cast = <Patched as CastReduce>::cast(array.as_view(), &target)?
        .ok_or_else(|| vortex_err!("cast of an all-valid inner should push down"))?;
    assert!(cast.execute::<Canonical>(&mut ctx).is_err());
    Ok(())
}

#[hegel::test]
fn fill_null(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array, expected, ..
    } = fixture(&tc, &mut ctx).unwrap();
    let fill = tc.draw(gs::integers::<i32>());
    let filled = <Patched as FillNullReduce>::fill_null(array.as_view(), &Scalar::from(fill))
        .unwrap()
        .unwrap();
    assert_arrays_eq!(
        filled,
        PrimitiveArray::from_iter(expected.iter().map(|v| v.unwrap_or(fill))),
        &mut ctx
    );
}

#[hegel::test]
fn mask(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let Fixture {
        array, expected, ..
    } = fixture(&tc, &mut ctx).unwrap();
    let stride = tc.draw(gs::integers::<usize>().min_value(1).max_value(17));
    let phase = tc.draw(gs::integers::<usize>().max_value(stride - 1));
    let keep: Vec<bool> = (0..expected.len()).map(|i| i % stride != phase).collect();
    let masked = <Patched as MaskKernel>::mask(
        array.as_view(),
        &BoolArray::from_iter(keep.iter().copied()).into_array(),
        &mut ctx,
    )
    .unwrap()
    .unwrap();
    assert_arrays_eq!(
        masked,
        PrimitiveArray::from_option_iter(
            expected
                .iter()
                .zip(&keep)
                .map(|(&v, &keep)| v.filter(|_| keep))
        ),
        &mut ctx
    );
}

#[hegel::test]
fn not(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(2100));
    let mut positions = tc.draw(gs::vecs(gs::integers::<usize>().max_value(len - 1)).max_size(20));
    positions.push(len - 1);
    positions.sort_unstable();
    positions.dedup();
    let mut rows: Vec<_> = (0..len)
        .map(|i| (i % 7 != 0).then_some(i % 3 == 0))
        .collect();
    let values: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let value = (i % 4 != 0).then_some(i % 2 == 0);
            rows[row] = value;
            value
        })
        .collect();
    let inner = BoolArray::from_iter((0..len).map(|i| (i % 7 != 0).then_some(i % 3 == 0)));
    let patches = Patches::new(
        len,
        0,
        PrimitiveArray::from_iter(positions.iter().map(|&i| u32::try_from(i).unwrap()))
            .into_array(),
        BoolArray::from_iter(values).into_array(),
        None,
        &mut ctx,
    )
    .unwrap();
    let array = Patched::from_array_and_patches(inner.into_array(), &patches, &mut ctx).unwrap();
    let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
    let sliced = <Patched as SliceKernel>::slice(array.as_view(), start..len, &mut ctx)
        .unwrap()
        .unwrap();
    let inverted = <Patched as NotReduce>::invert(sliced.as_::<Patched>())
        .unwrap()
        .unwrap();
    assert_arrays_eq!(
        inverted,
        BoolArray::from_iter(rows[start..].iter().map(|v| v.map(|v| !v))),
        &mut ctx
    );
}
