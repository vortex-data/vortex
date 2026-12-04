// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `ST_Distance(geom, const) <op> radius` pruning.

use geo::Rect as SpatialRect;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_expr::stats::rewrite::StatsRewriteRule;
use vortex_session::VortexSession;

use super::aabb_stat;
use super::compare_bounds;
use super::geometry_and_constant;
use super::lit;
use super::max_dist_sq;
use super::min_dist_sq;
use super::query_aabb;
use crate::scalar_fn::distance::SpatialDistance;

/// Prunes chunks for `ST_Distance(geom, const) <op> r` filters.
///
/// All four comparisons prune: `<= r` / `< r` skip a chunk whose box is wholly beyond `r` (box
/// min-distance); `>= r` / `> r` skip one wholly within `r` (box max-distance). `==` / `!=` don't
/// prune.
#[derive(Debug)]
pub struct SpatialDistancePrune;

impl StatsRewriteRule for SpatialDistancePrune {
    fn scalar_fn_id(&self) -> ScalarFnId {
        // The predicate root is the comparison, not `SpatialDistance`, so key on `Compare`.
        Compare.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        // Only the ordered comparisons prune today. `== r` could prune in the future (a chunk is
        // provably empty when `r` lies outside its box's [min, max] distance interval), it's just
        // not implemented. `!= r` cannot: pruning would need every row's distance to equal `r`,
        // which an AABB can't prove.
        let options = expr.as_::<Compare>();

        // The proof holds in each order for a radius that is not `NaN` or a zero. These orders
        // differ only for a `NaN` distance. Such a row has a `NaN` coordinate, which makes the zone
        // box the whole plane (see `GeometryAabb`), so no order prunes its chunk. With a zero
        // radius, the proof needs an order in which `-0.0 = +0.0`.
        let zeros_equal = matches!(
            options.compare_mode().float_order(),
            Some(FloatOrder::ZerosEqual | FloatOrder::Canonical | FloatOrder::Ieee754)
        );
        if !zeros_equal && !options.compare_mode().is_total_order() {
            return Ok(None);
        }

        let op = options.operator();
        if !matches!(
            op,
            CompareOperator::Lte | CompareOperator::Lt | CompareOperator::Gte | CompareOperator::Gt
        ) {
            return Ok(None);
        }

        // The left operand must be `SpatialDistance(geom, const)`; the right, the radius literal.
        let distance = expr.child(0);
        if distance.as_opt::<SpatialDistance>().is_none() {
            return Ok(None);
        }
        let Some(radius) = expr.child(1).as_opt::<Literal>() else {
            return Ok(None);
        };
        // Casts any primitive radius (filters arrive uncoerced, so integer literals are
        // legitimate); a null or non-primitive (e.g. extension-typed) literal has no value to
        // reason about, decline and scan, never error.
        let Ok(radius) = f64::try_from(radius) else {
            return Ok(None);
        };
        // A NaN radius has no sound proof, and a positive radius whose square overflows to `+Inf`
        // or underflows into the subnormal range (including `0.0`) loses precision in `r^2` and
        // its FMA residual, which can falsify comparisons against `min_dist_sq`/`max_dist_sq`.
        let r2 = radius * radius;
        if radius.is_nan()
            || (radius > 0.0 && (!r2.is_finite() || r2 < f64::MIN_POSITIVE))
            || (!zeros_equal && radius == 0.0)
        {
            return Ok(None);
        }

        let Some((geom, constant)) = geometry_and_constant(distance)? else {
            return Ok(None);
        };
        let Some(query) = query_aabb(constant, session)? else {
            return Ok(None);
        };
        Ok(distance_prune_proof(geom, query, op, radius))
    }
}

/// Build the prune proof for `ST_Distance(geom, const) <op> radius`, or `None` when this
/// operator/radius cannot prune. The box-to-box distance bounds every row's true distance for any
/// geometry types: `<=` / `<` prune a chunk whose box is wholly beyond `radius` (min
/// box-distance); `>=` / `>` prune one wholly within it (max box-distance).
///
/// A distance is always `>= 0`, which decides the degenerate radii up front.
fn distance_prune_proof(
    geom: &BoundExpression,
    query: SpatialRect<f64>,
    op: CompareOperator,
    radius: f64,
) -> Option<BoundExpression> {
    // A distance is always non-negative, so degenerate radii resolve without touching the box.
    match op {
        // `<= r` / `< r` with a negative radius (or zero, for `<`) match nothing: prune every chunk.
        CompareOperator::Lte if radius < 0.0 => return Some(lit(true)),
        CompareOperator::Lt if radius <= 0.0 => return Some(lit(true)),
        // `>= r` / `> r` with a negative radius (or zero, for `>=`) match all rows: never prune.
        // Also decline `> 0.0` so squaring tiny coordinates cannot underflow `max_dist_sq` to `0.0`
        // and drop a row whose `hypot` distance is positive.
        CompareOperator::Gte if radius <= 0.0 => return None,
        CompareOperator::Gt if radius <= 0.0 => return None,
        _ => {}
    }
    // Compared squared to avoid a `sqrt`; all operands are `>= 0`.
    // Widen `r^2` conservatively to cover both `radius * radius` rounding and distance-side
    // rounding (`hypot` plus axis subtraction, squaring, and addition in `min_dist_sq` /
    // `max_dist_sq`), so boundary matches are never falsely pruned.
    let aabb = aabb_stat(geom);
    let (r2_hi, r2_lo) = if radius == 0.0 {
        (0.0, 0.0)
    } else {
        let r_hi = radius.next_up();
        let r2_hi = r_hi * r_hi;
        let r2_hi = if r_hi.mul_add(r_hi, -r2_hi) > 0.0 {
            r2_hi.next_up()
        } else {
            r2_hi
        } * (1.0 + 4.0 * f64::EPSILON);

        let r_lo = radius.next_down();
        let r2_lo = r_lo * r_lo;
        let r2_lo = if r_lo.mul_add(r_lo, -r2_lo) < 0.0 {
            r2_lo.next_down()
        } else {
            r2_lo
        } * (1.0 - 4.0 * f64::EPSILON);

        (r2_hi, r2_lo)
    };
    if matches!(op, CompareOperator::Lte | CompareOperator::Lt) && !r2_hi.is_finite() {
        return None;
    }
    if matches!(op, CompareOperator::Gte | CompareOperator::Gt)
        && radius > 0.0
        && r2_lo < f64::MIN_POSITIVE
    {
        return None;
    }
    Some(match op {
        // Beyond the threshold: even the nearest the box can be exceeds `r`.
        CompareOperator::Lte => {
            compare_bounds(CompareOperator::Gt, min_dist_sq(&aabb, query), lit(r2_hi))
        }
        CompareOperator::Lt => {
            compare_bounds(CompareOperator::Gte, min_dist_sq(&aabb, query), lit(r2_hi))
        }
        // Within the threshold: even the farthest the box can be is below `r`.
        CompareOperator::Gte => {
            compare_bounds(CompareOperator::Lt, max_dist_sq(&aabb, query), lit(r2_lo))
        }
        CompareOperator::Gt => {
            compare_bounds(CompareOperator::Lte, max_dist_sq(&aabb, query), lit(r2_lo))
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::EmptyOptions;
    use vortex_array::scalar_fn::builtin::compare::Compare;
    use vortex_array::scalar_fn::builtin::compare::CompareOptions;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_error::VortexResult;
    use vortex_expr::BoundExpression;
    use vortex_expr::ScalarFnExprExt;
    use vortex_expr::compare_with_mode;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
    use vortex_expr::stats::rewrite::StatsRewriteRule;

    use super::SpatialDistancePrune;
    use crate::prune::test_harness::aabb_zone_map;
    use crate::prune::test_harness::empty_zone_map;
    use crate::scalar_fn::distance::SpatialDistance;
    use crate::test_harness::linestring_column;
    use crate::test_harness::point_column;
    use crate::test_harness::rect_column;
    use crate::test_harness::spatial_session;

    /// Run the rule against `SpatialDistance(root, origin) <operator> radius`, operands swapped when
    /// `geom_first` is false. The radius is any literal scalar, matching the uncoerced filter
    /// expressions the rule sees in production.
    fn falsify_distance(
        operator: CompareOperator,
        geom_first: bool,
        radius: impl Into<Scalar>,
    ) -> VortexResult<Option<BoundExpression>> {
        falsify_distance_in(
            CompareOptions::new(operator, CompareMode::TOTAL_ORDER),
            geom_first,
            radius,
        )
    }

    /// As [`falsify_distance`], with the full options of the comparison.
    fn falsify_distance_in(
        options: CompareOptions,
        geom_first: bool,
        radius: impl Into<Scalar>,
    ) -> VortexResult<Option<BoundExpression>> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let scope = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let operands = if geom_first {
            [root(), lit(origin)]
        } else {
            [lit(origin), root()]
        };
        let distance = SpatialDistance.new_expr(EmptyOptions, operands);
        let predicate = Compare
            .new_expr(options, [distance, lit(radius.into())])
            .bind(&scope)?;

        SpatialDistancePrune.falsify(&predicate, &session)
    }

    /// Each order prunes for a radius that is not a zero. With a zero radius, only the orders in
    /// which the zeros are equal prune.
    #[rstest]
    #[case::zeros_equal(FloatOrder::ZerosEqual, 0.5, true)]
    #[case::canonical(FloatOrder::Canonical, 0.5, true)]
    #[case::ieee754(FloatOrder::Ieee754, 0.5, true)]
    #[case::total_order(FloatOrder::TotalOrder, 0.5, true)]
    #[case::zeros_equal_zero_radius(FloatOrder::ZerosEqual, 0.0, true)]
    #[case::total_order_zero_radius(FloatOrder::TotalOrder, 0.0, false)]
    fn prunes_in_each_order(
        #[case] float_order: FloatOrder,
        #[case] radius: f64,
        #[case] prunes: bool,
    ) -> VortexResult<()> {
        let mode = CompareMode::new(float_order);
        let options = CompareOptions::new(CompareOperator::Lte, mode);

        let Some(proof) = falsify_distance_in(options, true, radius)? else {
            assert!(!prunes);
            return Ok(());
        };
        assert!(prunes);

        let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let zones = aabb_zone_map(&dtype, &[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])?;
        let mask = zones.prune(&proof, &spatial_session())?;

        assert_eq!(mask.iter().collect::<Vec<_>>(), [false, true]);
        Ok(())
    }

    /// A row with a `NaN` coordinate has a `NaN` distance, which satisfies `>= r` in `Canonical`
    /// and can satisfy `<= r` as a negative `NaN` in `ZerosEqual`. Its zone box is the whole
    /// plane, which no comparison prunes, while a zone of finite points next to it still prunes.
    #[rstest]
    #[case::gte(CompareOperator::Gte, [true, false])]
    #[case::gt(CompareOperator::Gt, [true, false])]
    #[case::lte(CompareOperator::Lte, [true, false])]
    #[case::lt(CompareOperator::Lt, [true, false])]
    fn whole_plane_zone_is_kept(
        #[case] operator: CompareOperator,
        #[case] kept: [bool; 2],
    ) -> VortexResult<()> {
        let (radius, finite_zone) = match operator {
            CompareOperator::Gte | CompareOperator::Gt => (1.0, [0.0, 0.0, 0.0, 0.0]),
            _ => (0.5, [1.0, 0.0, 1.0, 0.0]),
        };

        for float_order in [
            FloatOrder::ZerosEqual,
            FloatOrder::Canonical,
            FloatOrder::Ieee754,
            FloatOrder::TotalOrder,
        ] {
            let mode = CompareMode::new(float_order);
            let proof = falsify_distance_in(CompareOptions::new(operator, mode), true, radius)?
                .expect("each order prunes for a radius that is not a zero");

            let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
            let whole_plane = [
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::INFINITY,
            ];
            let zones = aabb_zone_map(&dtype, &[whole_plane, finite_zone])?;
            let mask = zones.prune(&proof, &spatial_session())?;

            // The mask is true for a pruned zone.
            let pruned = mask.iter().collect::<Vec<_>>();
            assert_eq!(pruned, kept.map(|k| !k), "{operator} in {float_order}");
        }
        Ok(())
    }

    /// A null geometry literal (`ST_Distance(geom, NULL) <= r`) declines cleanly instead of
    /// erroring in the stats rewrite: the all-null predicate can never prune.
    #[test]
    fn null_literal_is_not_pruned() -> VortexResult<()> {
        let session = spatial_session();

        let scope = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let null_query = Scalar::null(scope.as_nullable());
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(null_query)]);
        let predicate = Compare
            .new_expr(
                CompareOptions::new(CompareOperator::Lte, CompareMode::TOTAL_ORDER),
                [distance, lit(0.5f64)],
            )
            .bind(&scope)?;

        assert!(
            SpatialDistancePrune
                .falsify(&predicate, &session)?
                .is_none()
        );
        Ok(())
    }

    /// All four distance comparisons prune (`<=`/`<` via min-distance, `>=`/`>` via max-distance);
    /// `==`/`!=` are left to the scan. Zones right on the `radius` boundary stay unpruned so
    /// floating-point rounding in `hypot` vs squared distance never drops a match.
    #[rstest]
    #[case(CompareOperator::Lte, Some([false, false, true]))]
    #[case(CompareOperator::Lt, Some([false, false, true]))]
    #[case(CompareOperator::Gt, Some([true, false, false]))]
    #[case(CompareOperator::Gte, Some([true, false, false]))]
    #[case(CompareOperator::Eq, None)]
    #[case(CompareOperator::NotEq, None)]
    fn prunes_distance_comparisons(
        #[case] operator: CompareOperator,
        #[case] expected: Option<[bool; 3]>,
    ) -> VortexResult<()> {
        let proof = falsify_distance(operator, true, 0.5)?;
        assert_eq!(proof.is_some(), expected.is_some());
        if let Some(expected) = expected {
            let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
            let zones = aabb_zone_map(
                &dtype,
                &[
                    [0.0, 0.0, 0.0, 0.0],
                    [0.5, 0.0, 0.5, 0.0],
                    [1.0, 0.0, 1.0, 0.0],
                ],
            )?;
            let mask = zones.prune(&proof.unwrap(), &spatial_session())?;
            assert_eq!(mask.iter().collect::<Vec<_>>(), expected);
        }
        Ok(())
    }

    /// Distance is symmetric: both operand orders produce a proof.
    #[rstest]
    #[case(true)]
    #[case(false)]
    fn falsifies_either_operand_order(#[case] geom_first: bool) -> VortexResult<()> {
        let proof =
            falsify_distance(CompareOperator::Lte, geom_first, 0.5)?.expect("distance proof");
        let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let zones = aabb_zone_map(&dtype, &[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])?;
        assert_eq!(
            zones
                .prune(&proof, &spatial_session())?
                .iter()
                .collect::<Vec<_>>(),
            [false, true]
        );
        Ok(())
    }

    /// A NaN radius or a positive radius whose square overflows (`+Inf`, `1e200`) or underflows
    /// (`1e-200`) must decline pruning across all ordered comparisons.
    #[test]
    fn non_finite_or_degenerate_squared_radius_never_prunes() -> VortexResult<()> {
        let operators = [
            CompareOperator::Lte,
            CompareOperator::Lt,
            CompareOperator::Gte,
            CompareOperator::Gt,
        ];
        for radius in [f64::NAN, f64::INFINITY, 1e200, 1e-200, 2.3e-162] {
            for operator in operators {
                assert!(
                    falsify_distance(operator, true, radius)?.is_none(),
                    "radius {radius} must not prune for {operator}"
                );
            }
        }
        Ok(())
    }

    /// A query geometry containing any `NaN` ordinate (including `POINT EMPTY`, a partial `NaN`
    /// coordinate, a `LineString` with one `NaN` vertex, or a `Rect` with a `NaN` corner) must
    /// decline pruning rather than propagating `NaN` into `min_dist_sq`/`max_dist_sq`.
    #[test]
    fn nan_query_geometry_never_prunes() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();
        let scope = point_column(vec![0.0], vec![0.0])?.dtype().clone();

        let queries = [
            point_column(vec![f64::NAN], vec![f64::NAN])?.execute_scalar(0, &mut ctx)?,
            point_column(vec![f64::NAN], vec![0.0])?.execute_scalar(0, &mut ctx)?,
            linestring_column(vec![vec![(0.0, 0.0), (f64::NAN, 1.0)]])?
                .execute_scalar(0, &mut ctx)?,
            rect_column(vec![(0.0, 0.0, f64::NAN, 1.0)])?.execute_scalar(0, &mut ctx)?,
        ];
        for operator in [
            CompareOperator::Lte,
            CompareOperator::Lt,
            CompareOperator::Gte,
            CompareOperator::Gt,
        ] {
            for query in &queries {
                let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(query.clone())]);
                let predicate = Compare
                    .new_expr(
                        CompareOptions::new(operator, CompareMode::TOTAL_ORDER),
                        [distance, lit(1.0f64)],
                    )
                    .bind(&scope)?;
                assert!(
                    SpatialDistancePrune
                        .falsify(&predicate, &session)?
                        .is_none(),
                    "NaN query must not produce a prune proof for {operator}"
                );
            }
        }
        Ok(())
    }

    /// Rounding on either `radius^2` or `min_dist_sq`/`max_dist_sq` (and `ST_Distance > 0`
    /// underflow) must not prune a point sitting right on the distance boundary.
    #[test]
    fn rounded_squared_radius_never_prunes_boundary_match() -> VortexResult<()> {
        let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        // Distance from (0, 0) to (2, 2) is `sqrt(8.0)`, whose f64 square rounds above 8.0.
        let proof =
            falsify_distance(CompareOperator::Gte, true, 8.0_f64.sqrt())?.expect("gte proof");
        let zones = aabb_zone_map(&dtype, &[[2.0, 2.0, 2.0, 2.0]])?;
        assert_eq!(
            zones
                .prune(&proof, &spatial_session())?
                .iter()
                .collect::<Vec<_>>(),
            [false]
        );

        // `(1, 3 * 2^-28)` has `hypot == 1.0` (matches `<= 1`), while `min_dist_sq` rounds to
        // `1.0.next_up()`.
        let proof = falsify_distance(CompareOperator::Lte, true, 1.0)?.expect("lte proof");
        let dy = 3.0 * 2.0_f64.powi(-28);
        let zones = aabb_zone_map(&dtype, &[[1.0, dy, 1.0, dy]])?;
        assert_eq!(
            zones
                .prune(&proof, &spatial_session())?
                .iter()
                .collect::<Vec<_>>(),
            [false]
        );

        // `ST_Distance > 0` with `ZerosEqual` must not prune via squared distance, where a tiny
        // coordinate like `(1e-200, 0)` underflows `max_dist_sq` to `0.0`.
        let gt_zero = CompareOptions::new(
            CompareOperator::Gt,
            CompareMode::new(FloatOrder::ZerosEqual),
        );
        assert!(falsify_distance_in(gt_zero, true, 0.0)?.is_none());
        Ok(())
    }

    /// A negative radius prunes every zone - vacuously sound: `distance <= r < 0` matches no row.
    #[test]
    fn negative_radius_prunes_vacuously() -> VortexResult<()> {
        let proof =
            falsify_distance(CompareOperator::Lte, true, -0.5)?.expect("negative-radius proof");
        let dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let zones = aabb_zone_map(&dtype, &[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])?;
        assert_eq!(
            zones
                .prune(&proof, &spatial_session())?
                .iter()
                .collect::<Vec<_>>(),
            [true, true]
        );
        Ok(())
    }

    /// An uncoerced integer radius is rejected while binding the comparison.
    #[test]
    fn uncoerced_integer_radius_fails_to_bind() -> VortexResult<()> {
        assert!(falsify_distance(CompareOperator::Lte, true, 10i64).is_err());
        Ok(())
    }

    /// A null radius has no value to reason about; the rule declines and the chunk is scanned.
    #[test]
    fn null_radius_never_prunes() -> VortexResult<()> {
        let radius = Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable));
        assert!(falsify_distance(CompareOperator::Lte, true, radius)?.is_none());
        Ok(())
    }

    /// A geometry scalar is not a numeric radius, so the comparison fails while binding.
    #[test]
    fn test_extension_radius_fails_binding() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let geometry = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let scope = geometry.dtype().clone();
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(geometry.clone())]);
        let predicate = Compare.new_expr(
            CompareOptions::new(CompareOperator::Lte, CompareMode::TOTAL_ORDER),
            [distance, lit(geometry)],
        );
        let error = predicate
            .bind(&scope)
            .expect_err("a geometry scalar cannot be compared with a numeric distance");
        assert!(
            error
                .to_string()
                .contains("Comparison requires equal dtypes ignoring nullability")
        );

        Ok(())
    }

    /// A non-geometry scope is rejected while binding, before stats rewriting.
    #[test]
    fn unsupported_scope_is_not_pruned() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let scope = DType::Primitive(PType::F64, Nullability::NonNullable);
        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(origin)]);
        let predicate = compare_with_mode(
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
            distance,
            lit(0.5f64),
        );
        assert!(predicate.bind(&scope).is_err());
        Ok(())
    }

    /// A comparison that does not wrap `SpatialDistance` is left untouched.
    #[test]
    fn ignores_non_distance_comparison() -> VortexResult<()> {
        let session = spatial_session();
        let scope = point_column(vec![0.0], vec![0.0])?.dtype().clone();

        let predicate = compare_with_mode(
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
            lit(1.0f64),
            lit(2.0f64),
        )
        .bind(&scope)?;
        assert!(
            SpatialDistancePrune
                .falsify(&predicate, &session)?
                .is_none()
        );
        Ok(())
    }

    /// End-to-end over a hand-built zone map: the far chunk is skipped, the near one kept.
    #[test]
    fn prunes_far_chunk_keeps_near() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let point_dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        // Chunk 0 near the origin (0,0..1,1), chunk 1 far away (100,100..101,101).
        let zone_map = aabb_zone_map(
            &point_dtype,
            &[[0.0, 0.0, 1.0, 1.0], [100.0, 100.0, 101.0, 101.0]],
        )?;

        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(origin)]);
        let predicate = compare_with_mode(
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
            distance,
            lit(0.5f64),
        );
        let proof = predicate
            .bind(&point_dtype)?
            .falsify(&session)?
            .expect("distance filter should be falsifiable");

        // `true` means the zone is pruned: chunk 0 (near origin) is kept, chunk 1 (far) is skipped.
        let mask = zone_map.prune(&proof, &session)?;
        assert_eq!(mask.iter().collect::<Vec<bool>>(), vec![false, true]);
        Ok(())
    }

    /// The true-distance prune skips a chunk that is *diagonally* farther than `r`, even though
    /// neither axis alone exceeds `r`, the case a per-axis box-overlap test would wrongly keep.
    #[test]
    fn prunes_diagonally_distant_chunk() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let point_dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        // One chunk, AABB (0.8,0.8)..(0.9,0.9): each axis is only 0.8 from the origin (<= r = 1), but
        // the near corner is sqrt(0.8^2 + 0.8^2) ~= 1.13 away (> 1), so no point in the box is within 1.
        let zone_map = aabb_zone_map(&point_dtype, &[[0.8, 0.8, 0.9, 0.9]])?;

        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(origin)]);
        let predicate = compare_with_mode(
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
            distance,
            lit(1.0f64),
        );
        let proof = predicate
            .bind(&point_dtype)?
            .falsify(&session)?
            .expect("distance filter should be falsifiable");

        assert_eq!(
            zone_map
                .prune(&proof, &session)?
                .iter()
                .collect::<Vec<bool>>(),
            vec![true],
        );
        Ok(())
    }

    /// A `>= r` filter prunes a chunk lying wholly *within* `r` (every row nearer than `r`, so none
    /// satisfy `>= r`) via the box max-distance, while a chunk beyond `r` is kept.
    #[test]
    fn prunes_within_chunk_for_far_filter() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let point_dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        // Chunk 0 (AABB 0,0..0.5,0.5, farthest corner ~= 0.707) is entirely within 2 of the origin;
        // chunk 1 (100,100..101,101) is entirely beyond it.
        let zone_map = aabb_zone_map(
            &point_dtype,
            &[[0.0, 0.0, 0.5, 0.5], [100.0, 100.0, 101.0, 101.0]],
        )?;

        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(origin)]);
        let proof = compare_with_mode(
            CompareOperator::Gte,
            CompareMode::TOTAL_ORDER,
            distance,
            lit(2.0f64),
        )
        .bind(&point_dtype)?
        .falsify(&session)?
        .expect("distance filter should be falsifiable");

        // Chunk 0 (within 2) is pruned for `>= 2`; chunk 1 (beyond 2) is kept.
        let mask = zone_map.prune(&proof, &session)?;
        assert_eq!(mask.iter().collect::<Vec<bool>>(), vec![true, false]);
        Ok(())
    }

    #[test]
    fn missing_aabb_stat_keeps_all_zones() -> VortexResult<()> {
        let session = spatial_session();
        let mut ctx = session.create_execution_ctx();

        let point_dtype = point_column(vec![0.0], vec![0.0])?.dtype().clone();
        let zone_map = empty_zone_map(&point_dtype)?;

        let origin = point_column(vec![0.0], vec![0.0])?.execute_scalar(0, &mut ctx)?;
        let distance = SpatialDistance.new_expr(EmptyOptions, [root(), lit(origin)]);
        let proof = compare_with_mode(
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
            distance,
            lit(0.5f64),
        )
        .bind(&point_dtype)?
        .falsify(&session)?
        .expect("distance filter should be falsifiable");

        let mask = zone_map.prune(&proof, &session)?;
        assert_eq!(mask.iter().collect::<Vec<bool>>(), vec![false, false]);
        Ok(())
    }
}
