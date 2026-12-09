// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::max::Max;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::gt;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_mask::Mask;

use crate::execution::pipeline::Scan;
use crate::execution::pipeline::Split;
use crate::execution::pipeline::Turn;
use crate::execution::pipeline::synthetic::SyntheticPlan;
use crate::execution::zone_map::ZoneMap;
use crate::plan::*;
use crate::test::SESSION;

fn placeholder(dtype: DType, rows: u64) -> PlanRef {
    SyntheticPlan::new(dtype, rows, Vec::new(), |_, _, _| {
        unreachable!("proof test does not execute payloads")
    })
    .into_plan()
}

fn primitive(ptype: PType, nullability: Nullability) -> DType {
    DType::Primitive(ptype, nullability)
}

fn max_zones_dtype(dtype: &DType) -> VortexResult<(AggregateFnRef, DType)> {
    let max = Max.bind(NumericalAggregateOpts::skip_nans());
    let state = max
        .state_dtype(dtype)
        .ok_or_else(|| vortex_err!("max does not support {dtype}"))?;
    let table = DType::Struct(
        StructFields::from_iter([(max.to_string(), state.as_nullable())]),
        Nullability::NonNullable,
    );
    Ok((max, table))
}

/// Rebuilding a pruning plan over new zones discards the proof over the old ones.
#[test]
fn zoned_pruning_plan_with_new_zones_proves_them_again() -> VortexResult<()> {
    let dtype = primitive(PType::I32, Nullability::NonNullable);
    let (max, zones_dtype) = max_zones_dtype(&dtype)?;
    let zones = placeholder(zones_dtype.clone(), 2);
    let source = ZonedPlan::new(
        placeholder(dtype.clone(), 5),
        zones,
        3,
        vec![max.clone()].into(),
    )
    .into_plan();
    let falsifier = gt(root(), lit(5_i32))
        .bind(&dtype)?
        .falsify(&SESSION)?
        .ok_or_else(|| vortex_err!("filter has no falsifier"))?;
    let pruning = optimize(EvalPlan::try_new(falsifier, source)?.into_plan(), &SESSION)?;
    let pruning = pruning
        .as_opt::<Zoned>()
        .ok_or_else(|| vortex_err!("predicate did not become a pruning plan"))?;
    let proof = pruning
        .pruned_zones()
        .ok_or_else(|| vortex_err!("pruning plan has no proof"))?;

    let zone_map = |bounds: [i32; 2]| {
        let table = StructArray::from_fields(&[(
            max.to_string().as_str(),
            PrimitiveArray::from_option_iter(bounds.map(Some)).into_array(),
        )])?;
        ZoneMap::try_new(dtype.clone(), table, vec![max.clone()].into(), 3, 5)
    };
    let original = Mask::from_iter([true, false]);
    assert_eq!(proof.init(zone_map([3, 9])?, &SESSION)?, original);

    let new_zones = placeholder(zones_dtype, 2);
    let rebuilt = pruning
        .clone()
        .into_plan()
        .with_slots(vec![None, Some(LazyPlanRef::ready(new_zones))])?;
    let rebuilt_proof = rebuilt
        .as_opt::<Zoned>()
        .and_then(|zoned| zoned.pruned_zones())
        .ok_or_else(|| vortex_err!("rebuilt plan has no proof"))?;
    assert!(rebuilt_proof.get(&SESSION)?.is_none());
    let updated = Mask::from_iter([false, true]);
    assert_eq!(rebuilt_proof.init(zone_map([9, 3])?, &SESSION)?, updated);
    assert_eq!(rebuilt_proof.get(&SESSION)?, Some(updated));
    assert_eq!(proof.get(&SESSION)?, Some(original));
    Ok(())
}

/// A predicate that reads only a statistic the zone table does not store is not rewritten into a
/// pruning plan, so the table is never read.
#[test]
fn zoned_predicate_skips_a_zone_table_without_its_statistic() -> VortexResult<()> {
    let dtype = primitive(PType::I32, Nullability::NonNullable);
    let (max, zones_dtype) = max_zones_dtype(&dtype)?;
    let source = ZonedPlan::new(
        placeholder(dtype.clone(), 5),
        placeholder(zones_dtype, 2),
        3,
        vec![max].into(),
    )
    .into_plan();
    let falsifier = lt(root(), lit(5_i32))
        .bind(&dtype)?
        .falsify(&SESSION)?
        .ok_or_else(|| vortex_err!("filter has no falsifier"))?;

    let optimized = optimize(EvalPlan::try_new(falsifier, source)?.into_plan(), &SESSION)?;

    insta::assert_snapshot!(optimized.display_tree(), @"
    root: vortex.plan.eval(bool?, rows=5) expr=(stat($, vortex.min()) >= 5i32)
      child: vortex.plan.synthetic(i32, rows=5)
    ");
    Ok(())
}

/// Pruning a zoned plan with a final short zone expands to the exact requested row count without
/// panicking, and a truncated zone map returns an error instead of panicking on slice.
#[test]
fn zoned_pruning_handles_final_short_zone_and_truncated_zones() -> VortexResult<()> {
    let dtype = primitive(PType::I32, Nullability::NonNullable);
    let (max, zones_dtype) = max_zones_dtype(&dtype)?;
    let falsifier = gt(root(), lit(5_i32))
        .bind(&dtype)?
        .falsify(&SESSION)?
        .ok_or_else(|| vortex_err!("filter has no falsifier"))?;

    let build_pruning = |num_zones: u64, bounds: Vec<i32>| -> VortexResult<PlanRef> {
        let zones = placeholder(zones_dtype.clone(), num_zones);
        let source = ZonedPlan::new(
            placeholder(dtype.clone(), 5),
            zones,
            3,
            vec![max.clone()].into(),
        )
        .into_plan();
        let pruning = optimize(
            EvalPlan::try_new(falsifier.clone(), source)?.into_plan(),
            &SESSION,
        )?;
        let zoned = pruning
            .as_opt::<Zoned>()
            .ok_or_else(|| vortex_err!("predicate did not become a pruning plan"))?;
        let table = StructArray::from_fields(&[(
            max.to_string().as_str(),
            PrimitiveArray::from_option_iter(bounds.into_iter().map(Some)).into_array(),
        )])?;
        let zone_map = ZoneMap::try_new(dtype.clone(), table, vec![max.clone()].into(), 3, 5)?;
        zoned
            .pruned_zones()
            .ok_or_else(|| vortex_err!("missing proof"))?
            .init(zone_map, &SESSION)?;
        Ok(pruning)
    };

    // Final short zone (rows 3..5 of a 5-row plan with zone_len=3).
    let pruning = build_pruning(2, vec![3, 9])?;
    let mut scan = Scan::try_new(
        SESSION.clone(),
        pruning,
        vec![Split::all(0..5), Split::all(3..5)],
    )?;
    let mut outputs = Vec::new();
    loop {
        match scan.step()? {
            Turn::Output(split, array) => outputs.push((split, array.len())),
            Turn::Done => break,
            other => panic!("unexpected turn: {other:?}"),
        }
    }
    assert_eq!(outputs, vec![(0, 5), (1, 2)]);

    // Truncated zone table (only 1 zone for 5 rows with zone_len=3) returns an error cleanly.
    let truncated = build_pruning(1, vec![3])?;
    let mut scan = Scan::try_new(SESSION.clone(), truncated, vec![Split::all(3..5)])?;
    assert!(scan.step().is_err());
    Ok(())
}
