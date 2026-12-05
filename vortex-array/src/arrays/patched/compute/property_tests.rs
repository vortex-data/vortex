// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use hegel::TestCase;
use hegel::generators as gs;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::AggregateFnVTableExt;
use crate::aggregate_fn::EmptyOptions;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::is_constant::IsConstant;
use crate::aggregate_fn::fns::min_max::MinMax;
use crate::aggregate_fn::fns::nan_count::NanCount;
use crate::aggregate_fn::fns::null_count::NullCount;
use crate::aggregate_fn::fns::sum::Sum;
use crate::aggregate_fn::fns::sum_v2::SumV2;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::Patched;
use crate::arrays::PatchedArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::dict::TakeExecute;
use crate::arrays::filter::FilterKernel;
use crate::arrays::slice::SliceKernel;
use crate::assert_arrays_eq;
use crate::dtype::NativePType;
use crate::dtype::PType;
use crate::patches::Patches;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::operators::CompareOperator;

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

#[derive(Clone, Copy, Debug)]
enum Val {
    Null,
    Int(i64),
    Nan,
}

fn draw_val(tc: &TestCase, ptype: PType, nullable: bool) -> Val {
    if nullable && tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        return Val::Null;
    }
    match ptype {
        PType::U8 => Val::Int(tc.draw(gs::integers::<i64>().min_value(0).max_value(5))),
        PType::I64 => Val::Int(tc.draw(gs::sampled_from(&[-3, -1, 0, 2, i64::MAX, i64::MIN]))),
        PType::F64 if tc.draw(gs::booleans()) => Val::Nan,
        _ => Val::Int(tc.draw(gs::integers::<i64>().min_value(-3).max_value(3))),
    }
}

fn typed_array<T: NativePType>(
    vals: &[Val],
    nullable: bool,
    convert: impl Fn(i64) -> T,
    nan: Option<T>,
) -> ArrayRef {
    let values = vals.iter().map(|v| match *v {
        Val::Null => None,
        Val::Int(i) => Some(convert(i)),
        Val::Nan => nan,
    });
    if nullable {
        PrimitiveArray::from_option_iter(values).into_array()
    } else {
        PrimitiveArray::from_iter(values.map(Option::unwrap)).into_array()
    }
}

fn build(ptype: PType, nullable: bool, vals: &[Val]) -> ArrayRef {
    match ptype {
        PType::U8 => typed_array(vals, nullable, |i| u8::try_from(i).unwrap(), None),
        PType::I32 => typed_array(vals, nullable, |i| i32::try_from(i).unwrap(), None),
        PType::I64 => typed_array(vals, nullable, |i| i, None),
        PType::F64 => typed_array(vals, nullable, |i| i as f64, Some(f64::NAN)),
        _ => unreachable!(),
    }
}

/// Each aggregate kernel of a sliced `Patched` array agrees with the aggregate of its decoded rows,
/// over constant and primitive bases, and fires wherever its result is exactly derivable.
#[hegel::test]
fn aggregates(tc: TestCase) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let ptype = tc.draw(gs::sampled_from(&[
        PType::U8,
        PType::I32,
        PType::I64,
        PType::F64,
    ]));
    let nullable = tc.draw(gs::booleans());
    let constant = tc.draw(gs::booleans());
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(2100));
    let pool_len = if constant {
        1
    } else {
        tc.draw(gs::integers::<usize>().min_value(1).max_value(3))
    };
    let pool = (0..pool_len)
        .map(|_| draw_val(&tc, ptype, nullable))
        .collect::<Vec<_>>();
    let mut rows = (0..len)
        .map(|i| pool[(i * 7 + i / 13) % pool.len()])
        .collect::<Vec<_>>();
    let inner = if constant {
        let fill = build(ptype, nullable, &pool)
            .execute_scalar(0, &mut ctx)
            .unwrap();
        ConstantArray::new(fill, len).into_array()
    } else {
        build(ptype, nullable, &rows)
    };
    let mut positions = tc.draw(
        gs::vecs(gs::integers::<u32>().max_value(u32::try_from(len - 1).unwrap()))
            .min_size(1)
            .max_size(24),
    );
    positions.sort_unstable();
    positions.dedup();
    let values = positions
        .iter()
        .map(|&p| {
            let value = draw_val(&tc, ptype, nullable);
            rows[p as usize] = value;
            value
        })
        .collect::<Vec<_>>();
    let patches = Patches::new(
        len,
        0,
        PrimitiveArray::from_iter(positions.iter().copied()).into_array(),
        build(ptype, nullable, &values),
        None,
        &mut ctx,
    )
    .unwrap();
    let array = Patched::from_array_and_patches(inner, &patches, &mut ctx).unwrap();
    let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
    let end = tc.draw(gs::integers::<usize>().min_value(start + 1).max_value(len));
    let array = <Patched as SliceKernel>::slice(array.as_view(), start..end, &mut ctx)
        .unwrap()
        .unwrap();
    let dense = build(ptype, nullable, &rows[start..end]);

    let skip = NumericalAggregateOpts::skip_nans();
    let include = NumericalAggregateOpts::include_nans();
    let mut aggregates = vec![
        Sum.bind(skip),
        Sum.bind(include),
        SumV2.bind(skip),
        MinMax.bind(skip),
        MinMax.bind(include),
        NullCount.bind(EmptyOptions),
        IsConstant.bind(EmptyOptions),
    ];
    if ptype.is_float() {
        aggregates.push(NanCount.bind(EmptyOptions));
    }
    let session = VortexSession::empty();
    for aggregate in aggregates {
        let mut acc = aggregate.accumulator(dense.dtype()).unwrap();
        acc.accumulate(&dense, &mut ctx).unwrap();
        let expected = acc.finish().unwrap();

        let mut acc = aggregate.accumulator(array.dtype()).unwrap();
        acc.accumulate(&array, &mut ctx).unwrap();
        assert_eq!(acc.finish().unwrap(), expected, "{aggregate}");

        if !array.is::<Patched>() {
            continue;
        }
        let kernel = session
            .aggregate_fns()
            .find_aggregate_kernel(array.encoding_id(), aggregate.id())
            .unwrap();
        let partial = kernel.aggregate(&aggregate, &array, &mut ctx).unwrap();
        let is_sum = aggregate.is::<Sum>() || aggregate.is::<SumV2>();
        let must_fire = if constant {
            !(is_sum && ptype == PType::I64)
        } else {
            aggregate.is::<NullCount>() || (is_sum && matches!(ptype, PType::U8 | PType::I32))
        };
        assert!(partial.is_some() || !must_fire, "{aggregate} declined");
        if let Some(partial) = partial {
            let mut acc = aggregate.accumulator(array.dtype()).unwrap();
            acc.combine_partials(&partial).unwrap();
            assert_eq!(acc.finish().unwrap(), expected, "{aggregate} kernel");
        }
    }
}
