// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! File and zone pruning for spatial filters, using the [`GeometryAabb`] axis-aligned
//! bounding box (AABB) statistic.
//!
//! One module per predicate. To prune a new one: recover the geometry column and the constant
//! with `geometry_and_constant` (preserving operand order for asymmetric predicates), reduce the
//! constant with `query_aabb`, build the proof over `aabb_stat`, and register the rule in
//! [`crate::initialize`]. No new statistic or file-format change is needed.

mod contains;
mod distance;
mod intersects;
#[cfg(test)]
mod test_harness;

pub use contains::SpatialContainsPrune;
pub use distance::SpatialDistancePrune;
use geo::Rect as SpatialRect;
pub use intersects::SpatialIntersectsPrune;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::arrays::ConstantArray;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_expr::bound::checked_add;
use vortex_expr::bound::compare_with_mode;
use vortex_expr::bound::get_item;
use vortex_expr::bound::lit;
use vortex_expr::bound::numeric;
use vortex_expr::stats::bound::stat;
use vortex_functions::expr::bound::case_when;
use vortex_functions::expr::bound::ext_storage;
use vortex_session::VortexSession;

use crate::aggregate_fn::GeometryAabb;
use crate::aggregate_fn::aabb_of_array;
use crate::extension::is_native_geometry;

/// Splits a two-operand spatial predicate into the geometry column and the constant operand's scalar.
///
/// `None` means the rule must decline: the expression doesn't have the `f(column, constant)`
/// shape (in either operand order), or the column's dtype does not support [`GeometryAabb`].
/// Asymmetric predicates must also check which operand is the column when choosing their proof.
fn geometry_and_constant(
    expr: &BoundExpression,
) -> VortexResult<Option<(&BoundExpression, &Scalar)>> {
    // Zone predicates use the column as their root; file predicates refer to it through fields.
    let (lhs, rhs) = (expr.child(0), expr.child(1));
    let (geom, constant) = if is_column(lhs) {
        (lhs, rhs)
    } else if is_column(rhs) {
        (rhs, lhs)
    } else {
        return Ok(None);
    };

    // A `GeometryAabb` stat reference only binds for dtypes it supports; anything else (e.g. a
    // WKB column) must fall through to the scan.
    if !is_native_geometry(geom.dtype()) {
        return Ok(None);
    }

    Ok(constant.as_opt::<Literal>().map(|scalar| (geom, scalar)))
}

fn is_column(mut expr: &BoundExpression) -> bool {
    while expr.is::<GetItem>() {
        expr = expr.child(0);
    }
    expr.is_root()
}

/// The finite 2D bounding box of a constant geometry of any native type, or `None` when the
/// constant is null, empty, or contains any non-finite (`NaN` / `±Inf`) coordinate.
///
/// Prove claims against this box rather than the constant itself: the constant lies inside it,
/// so whatever holds for the box holds for the geometry. Declining on non-finite coordinates keeps
/// `NaN` and `±Inf` out of pruning expressions where Vortex's total-order comparisons could
/// otherwise falsely prune zones.
fn query_aabb(
    constant: &Scalar,
    session: &VortexSession,
) -> VortexResult<Option<SpatialRect<f64>>> {
    // A null or non-native geometry literal has no extent to prove against, so it can never prune.
    if constant.is_null() || !is_native_geometry(constant.dtype()) {
        return Ok(None);
    }
    let mut exec = session.create_execution_ctx();
    let single = ConstantArray::new(constant.clone(), 1).into_array();
    // `aabb_of_array` widens any `NaN` ordinate to `(-inf, -inf)..(inf, inf)`, so requiring finite
    // corners rejects both `NaN` (including `POINT EMPTY`) and infinite query coordinates.
    Ok(aabb_of_array(&single, &mut exec)?.filter(|rect| {
        rect.min().x.is_finite()
            && rect.min().y.is_finite()
            && rect.max().x.is_finite()
            && rect.max().y.is_finite()
    }))
}

/// The scope's AABB statistic, as the storage struct with `xmin`/`ymin`/`xmax`/`ymax` fields.
///
/// A missing statistic reads as null here; every proof built on top must let that null
/// propagate to its root, keeping the file or zone.
fn aabb_stat(geom: &BoundExpression) -> BoundExpression {
    // `ext_storage` unwraps the native `geoarrow.box` stat value to its backing struct, so
    // proofs can `get_item` the coordinate fields.
    ext_storage(stat(geom.clone(), GeometryAabb.bind(EmptyOptions)))
}

/// Lower bound on every row's squared distance to the query AABB: zero when the boxes overlap or
/// touch, positive iff they are strictly separated.
///
/// Prunes "near" predicates: `min_dist_sq > r^2` proves every row is farther than `r`.
fn min_dist_sq(aabb: &BoundExpression, query: SpatialRect<f64>) -> BoundExpression {
    let field = |name: &str| get_item(name, aabb.clone());
    // Per axis: gap = max(0, q_lo - aabb_hi, aabb_lo - q_hi), positive only when the intervals
    // are separated. The nearest two points of the boxes are one axis-gap apart per axis, so the
    // squared distance is gap_x^2 + gap_y^2 (squared throughout to avoid a sqrt).
    let gap = |q_lo: f64, q_hi: f64, lo: BoundExpression, hi: BoundExpression| {
        maximum(
            lit(0.0),
            maximum(
                numeric(NumericOperator::Sub, lit(q_lo), hi),
                numeric(NumericOperator::Sub, lo, lit(q_hi)),
            ),
        )
    };
    let dx = gap(query.min().x, query.max().x, field("xmin"), field("xmax"));
    let dy = gap(query.min().y, query.max().y, field("ymin"), field("ymax"));
    checked_add(square(dx), square(dy))
}

/// Upper bound on every row's squared distance to the query AABB.
///
/// Prunes "far" predicates: `max_dist_sq < r^2` proves every row is within `r`.
fn max_dist_sq(aabb: &BoundExpression, query: SpatialRect<f64>) -> BoundExpression {
    let field = |name: &str| get_item(name, aabb.clone());
    // Per axis: span = max(q_hi, aabb_hi) - min(q_lo, aabb_lo), the farthest two points of the
    // boxes can be apart. The nullable AABB field is the second `maximum`/`minimum` argument so
    // that `case_when`'s else branch carries the nullability - a missing stat propagates null.
    let span = |q_lo: f64, q_hi: f64, lo: BoundExpression, hi: BoundExpression| {
        numeric(
            NumericOperator::Sub,
            maximum(lit(q_hi), hi),
            minimum(lit(q_lo), lo),
        )
    };
    let dx = span(query.min().x, query.max().x, field("xmin"), field("xmax"));
    let dy = span(query.min().y, query.max().y, field("ymin"), field("ymax"));
    checked_add(square(dx), square(dy))
}

/// `e * e`.
fn square(e: BoundExpression) -> BoundExpression {
    numeric(NumericOperator::Mul, e.clone(), e)
}

/// Compares two f64 bounds of the query or zone.
fn compare_bounds(
    op: CompareOperator,
    lhs: BoundExpression,
    rhs: BoundExpression,
) -> BoundExpression {
    compare_with_mode(op, CompareMode::TOTAL_ORDER, lhs, rhs).vortex_expect("AABB bounds are f64")
}

/// `max(a, b)`.
fn maximum(a: BoundExpression, b: BoundExpression) -> BoundExpression {
    case_when(
        compare_bounds(CompareOperator::Gt, a.clone(), b.clone()),
        a,
        b,
    )
}

/// `min(a, b)`.
fn minimum(a: BoundExpression, b: BoundExpression) -> BoundExpression {
    case_when(
        compare_bounds(CompareOperator::Lt, a.clone(), b.clone()),
        a,
        b,
    )
}
