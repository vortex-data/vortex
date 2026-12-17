// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::array::VortexSessionExecute;
use vortex::array::assert_arrays_eq;
use vortex::array::builtins::ArrayBuiltins;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::Nullability;
use vortex::mask::Mask;
use vortex::session::VortexSession;

use super::*;
use crate::CanonicalCudaExt;
use crate::CudaSession;
use crate::kernel::narrow::tests::fixture;

fn request(lo: i64, hi: i64) -> FusedFilterRequest {
    FusedFilterRequest {
        ranges: vec![FusedRange {
            name: "key".to_owned(),
            lo,
            hi,
        }],
        equalities: Vec::new(),
        membership: Vec::new(),
        projected_fields: None,
        filter_only_fields: Vec::new(),
        whole_filter: true,
        max_selectivity: 1.0,
        full_route_max_selectivity: 1.0,
    }
}

#[test]
fn membership_declines_require_known_matching_generations() {
    let mut plan = FusedScan::default();
    let mut first = request(0, 10);
    first.membership.push(FusedMembership {
        name: "key".into(),
        probe: Arc::new(|_, _, _, _, _, _| Ok(true)),
        selectivity_rank: 1,
        num_keys: 2,
        generation: Some(1),
    });
    plan.remember(&first, false, "dense".into());
    assert_eq!(plan.memo(&first).as_deref(), Some("dense"));

    let mut next = first.clone();
    next.membership[0].generation = Some(2);
    assert!(plan.memo(&next).is_none());
    next.membership.push(first.membership[0].clone());
    for generation in [None, Some(0)] {
        next.membership[1].generation = generation;
        plan.remember(&next, false, "unknown".into());
        assert!(plan.memo(&next).is_none());
    }
    assert_eq!(plan.declines.len(), 1);
}

#[crate::test]
fn equal_size_membership_filters_can_change_selectivity() -> VortexResult<()> {
    let runtime = CurrentThreadRuntime::new();
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let key = PrimitiveArray::from_iter([1i32, 1, 1, 2]).into_array();
    let source = StructArray::from_fields(&[("key", key)])?.into_array();
    let plan = Arc::new(Mutex::new(FusedScan::default()));
    let mut req = request(1, 2);
    req.whole_filter = false;
    req.full_route_max_selectivity = 0.5;
    req.max_selectivity = 0.5;
    for (generation, key, expected_rows) in [(1, 1, 4), (2, 2, 1)] {
        req.membership = vec![FusedMembership {
            name: "key".into(),
            probe: runtime.block_on(synthetic_membership_probe(vec![key], &mut ctx))?,
            selectivity_rank: 1,
            num_keys: 1,
            generation: Some(generation),
        }];
        assert!(plan.lock().memo(&req).is_none());
        let mut stream = FusedStream::new(Some(Arc::clone(&plan)), req.clone());
        let mut input = std::iter::once(Ok(source.clone()));
        let output = stream
            .pull(&mut input, &runtime, &mut ctx)
            .expect("one batch")?;
        assert_eq!(output.len(), expected_rows);
        assert!(stream.pull(&mut input, &runtime, &mut ctx).is_none());
        assert_eq!(plan.lock().memo(&req).is_some(), generation == 1);
    }
    Ok(())
}

async fn check(input: ArrayRef, ranges: &[(i64, i64)], keys: ArrayRef) -> VortexResult<()> {
    let mut cpu = VortexSession::empty().create_execution_ctx();
    let mut ctx =
        CudaSession::create_execution_ctx(&crate::cuda_session())?.with_require_gpu_decode(true);
    let source = StructArray::from_fields(&[("key", input.clone()), ("payload", input.clone())])?
        .into_array();
    let mut prepared =
        PreparedFusedFilter::prepare(source, &request(ranges[0].0, ranges[0].1), &mut ctx).await?;
    let keys = keys.execute::<PrimitiveArray>(&mut cpu)?;
    let validity = keys.validity()?.execute_mask(keys.len(), &mut cpu)?;
    let keys = keys
        .into_array()
        .cast(DType::Primitive(PType::I64, Nullability::Nullable))?
        .execute::<PrimitiveArray>(&mut cpu)?;
    for &(lo, hi) in ranges {
        let req = request(lo, hi);
        let mask = Mask::from_iter(
            keys.to_buffer::<i64>()
                .iter()
                .enumerate()
                .map(|(i, &v)| validity.value(i) && v >= lo && v <= hi),
        );
        let expected = input.clone().filter(mask.clone())?;
        let (actual, outcome) = prepared.execute(&req, &mut ctx).await?;
        assert_eq!(outcome.survivors, mask.true_count() as u64);
        assert!(outcome.row_filtered());
        let actual = actual
            .as_::<Struct>()
            .unmasked_field(1)
            .clone()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(expected, actual, &mut cpu);
        // Also compare different runtime bounds against a cold plan, never only against itself.
        let source =
            StructArray::from_fields(&[("key", input.clone()), ("payload", input.clone())])?
                .into_array();
        let mut cold = PreparedFusedFilter::prepare(source, &req, &mut ctx).await?;
        let (cold, _) = cold.execute(&req, &mut ctx).await?;
        let cold = cold
            .as_::<Struct>()
            .unmasked_field(1)
            .clone()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(expected, cold, &mut cpu);
    }
    Ok(())
}

#[crate::test]
async fn fused_carrier_trees_nulls_tail_and_runtime_bounds() -> VortexResult<()> {
    let mut cpu = VortexSession::empty().create_execution_ctx();
    let ranges = [
        (i64::MIN, i64::MAX),
        (5, 4),
        (-100, -90),
        (10, 16),
        (i64::MAX, i64::MAX),
    ];
    for kind in [
        "primitive",
        "bitpacked",
        "for",
        "for_bitpacked",
        "dict",
        "delta",
        "runend",
        "sequence",
        "constant",
    ] {
        let input = fixture(kind, PType::I64, -100, 16, false)?;
        for range in [0..input.len(), 1..input.len().min(1031)] {
            let array = input.slice(range)?;
            let keys = array
                .clone()
                .execute::<PrimitiveArray>(&mut cpu)?
                .into_array();
            check(array, &ranges, keys).await?;
        }
    }
    Ok(())
}

#[crate::test]
async fn two_ranges_filter_and_restore_projected_fields_on_decline() -> VortexResult<()> {
    let rows = 1033;
    let key = PrimitiveArray::from_iter(0..rows).into_array();
    let parity = PrimitiveArray::from_iter((0..rows).map(|row| row % 2)).into_array();
    let payload = PrimitiveArray::from_iter((0..rows).map(|row| -row)).into_array();
    let input = StructArray::from_fields(&[
        ("key", key.clone()),
        ("parity", parity),
        ("payload", payload.clone()),
    ])?
    .into_array();
    let mut req = request(1001, 1032);
    req.ranges.push(FusedRange {
        name: "parity".into(),
        lo: 1,
        hi: 1,
    });
    req.filter_only_fields = vec!["key".into()];
    req.projected_fields = Some(vec!["key".into(), "payload".into()]);
    let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let mut cpu = VortexSession::empty().create_execution_ctx();
    let mut plan = PreparedFusedFilter::prepare(input, &req, &mut ctx).await?;
    let (result, outcome) = plan.execute(&req, &mut ctx).await?;
    let table = result.as_::<Struct>();
    assert_eq!(outcome.survivors, 16);
    assert_eq!(outcome.filter_only_columns, 1);
    assert_eq!(table.names().len(), 1);
    let selected = table
        .unmasked_field(0)
        .clone()
        .execute_cuda(&mut ctx)
        .await?
        .into_host(ctx.execution_ctx())
        .await?
        .into_array();
    let expected =
        PrimitiveArray::from_iter((1001..1033).step_by(2).map(|row: i32| -row)).into_array();
    assert_arrays_eq!(selected, expected, &mut cpu);

    req.max_selectivity = 0.001;
    req.full_route_max_selectivity = 0.001;
    let (result, outcome) = plan.execute(&req, &mut ctx).await?;
    assert!(outcome.selection_unprofitable);
    assert_eq!(outcome.filter_only_columns, 0);
    let table = result.as_::<Struct>();
    assert_eq!(table.names().len(), 2);
    for (i, expected) in [key, payload].into_iter().enumerate() {
        let actual = table
            .unmasked_field(i)
            .clone()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(actual, expected, &mut cpu);
    }
    Ok(())
}

#[test]
fn fused_decimal_carrier_uses_the_projected_schema() -> VortexResult<()> {
    let dtype = DecimalDType::new(15, 2);
    let expected =
        DecimalArray::from_option_iter([Some(123_i64), None, Some(-456)], dtype).into_array();
    let schema = Canonical::empty(expected.dtype()).into_array();
    let values = PrimitiveArray::from_option_iter([Some(123_i32), None, Some(-456)]);
    let result = wrap_carrier(&schema, values)?;
    assert!(result.is::<DecimalByteParts>());
    let mut cpu = VortexSession::empty().create_execution_ctx();
    assert_arrays_eq!(expected, result, &mut cpu);
    Ok(())
}
#[test]
fn fused_capacity_preserves_division_threshold() {
    for rows in [1usize, 3, 100, 10_000, i32::MAX as usize] {
        for threshold in [f64::MIN_POSITIVE, 0.1, 0.35, 1.0, 2.0] {
            let capacity = selectivity_capacity(rows, threshold);
            assert!(capacity as f64 / rows as f64 <= threshold);
            if capacity < rows {
                assert!((capacity + 1) as f64 / rows as f64 > threshold);
            }
        }
    }
}
