// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Row-function adapters for `geo_types` computation over native geometry columns.

use geo::BoundingRect;
use geo_types::Geometry;
use geo_types::Polygon as GeoPolygon;
use geo_types::Rect;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::Matcher;
use vortex_array::memory::BufferAllocatorRef;
use vortex_array::scalar_fn::unstable::row::InputElement;
use vortex_array::scalar_fn::unstable::row::OutputSink;
use vortex_array::scalar_fn::unstable::row::Preinitialized;
use vortex_array::scalar_fn::unstable::row::RowVisitor;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::extension::AnyNativeGeometry;
use crate::extension::build_polygon_storage;
use crate::extension::coordinate::Dimension;
use crate::extension::geometries;
use crate::extension::is_native_geometry;
use crate::extension::polygon_storage_dtype;

/// Check that the two operand dtypes of a binary geometry function have equal CRSs.
///
/// Each geometry kind is its own extension type, so geometry functions cannot require equal
/// operand dtypes the way Vortex's binary comparison and arithmetic do; they require equal CRSs
/// instead and never convert between them. A missing CRS matches only another missing CRS.
pub(crate) fn ensure_eq_crs(args: &[DType]) -> VortexResult<()> {
    if let [left, right] = args
        && let Some(left) = left
            .as_extension_opt()
            .and_then(AnyNativeGeometry::try_match)
        && let Some(right) = right
            .as_extension_opt()
            .and_then(AnyNativeGeometry::try_match)
    {
        vortex_ensure!(
            left.get_crs() == right.get_crs(),
            "geometry operands have different coordinate reference systems: {:?} != {:?}",
            left.get_crs(),
            right.get_crs()
        );
    }
    Ok(())
}

type ConstBoundingRects = (Option<Option<Rect<f64>>>, Option<Option<Rect<f64>>>);

/// Visit a binary geometry predicate, hoisting the bounding rectangle of a single constant
/// operand out of the row loop.
pub(crate) fn visit_binary_geo_predicate<V: RowVisitor>(
    visitor: V,
    compute: fn(&Geometry<f64>, &Geometry<f64>) -> bool,
    precheck: fn(&Rect<f64>, &Rect<f64>) -> Option<bool>,
) -> VortexResult<V::VisitResult> {
    visitor.visit_prepared::<(GeometryRow, GeometryRow), bool, ConstBoundingRects>(
        |(left, right)| {
            (
                left.map(BoundingRect::bounding_rect),
                right.map(BoundingRect::bounding_rect),
            )
        },
        move |constant_bounds, (left, right)| {
            let result = match constant_bounds {
                (Some(Some(left_bounds)), None) => right
                    .bounding_rect()
                    .and_then(|right_bounds| precheck(left_bounds, &right_bounds)),
                (None, Some(Some(right_bounds))) => left
                    .bounding_rect()
                    .and_then(|left_bounds| precheck(&left_bounds, right_bounds)),
                _ => None,
            };
            result.unwrap_or_else(|| compute(left, right))
        },
    )
}

/// Marker for native geometry input elements: accepts any native geometry column and presents each
/// row as a decoded `geo_types` geometry.
///
/// The two operands of a binary geo function need not share a geometry type, since distance,
/// containment and intersection across types are all meaningful, so this validates only that the
/// column is _some_ native geometry.
pub(crate) struct GeometryRow;

// SAFETY: The row-loop view is a geometry slice. Its `ViewLen` is the slice length, so every index
// below that length is valid for both checked and unchecked access.
unsafe impl InputElement for GeometryRow {
    type Column = Vec<Geometry<f64>>;
    type Constant = Geometry<f64>;
    type View<'a> = &'a [Geometry<f64>];
    type Elem<'a> = &'a Geometry<f64>;

    // A geometry row is decoded from its coordinate storage, which behind a null row holds arbitrary
    // coordinates that need not describe a well-formed geometry.
    const DENSE_SAFE: bool = false;
    // Decoding builds a geometry from stored coordinates, and a malformed one in a *valid* row is a
    // domain error rather than an infrastructural failure.
    const DECODE_INFALLIBLE: bool = false;

    fn validate(dtype: &DType) -> VortexResult<()> {
        vortex_ensure!(
            is_native_geometry(dtype),
            "spatial: operand {dtype} is not a native geometry type"
        );
        Ok(())
    }

    fn decode(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self::Column> {
        geometries(&array, ctx)
    }

    fn decode_constant(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self::Constant> {
        let mut geometries = Self::decode(array.slice(0..1)?, ctx)?;
        vortex_ensure_eq!(
            geometries.len(),
            1,
            "a geometry batch constant must decode to one value",
        );

        Ok(geometries
            .pop()
            .vortex_expect("the geometry batch constant length was validated"))
    }

    fn get(column: &Self::Column, index: usize) -> &Geometry<f64> {
        &column[index]
    }

    fn get_constant(constant: &Self::Constant) -> &Geometry<f64> {
        constant
    }

    fn view(column: &Self::Column) -> Self::View<'_> {
        column.as_slice()
    }

    fn get_from_view<'a>(view: &Self::View<'a>, index: usize) -> &'a Geometry<f64>
    where
        Self: 'a,
    {
        &view[index]
    }

    unsafe fn get_from_view_unchecked<'a>(view: &Self::View<'a>, index: usize) -> &'a Geometry<f64>
    where
        Self: 'a,
    {
        // SAFETY: The caller established that `index` is below `ViewLen::len` for this view, which
        // is the geometry slice length.
        unsafe { view.get_unchecked(index) }
    }
}

/// Row output for native 2-D polygons.
pub(crate) struct PolygonSink {
    polygons: Vec<GeoPolygon<f64>>,
    allocator: BufferAllocatorRef,
}

fn empty_polygon() -> GeoPolygon<f64> {
    GeoPolygon::new(geo_types::LineString::new(vec![]), vec![])
}

// SAFETY: `with_capacity` creates one initialized polygon per output row, and `Rows` is the
// corresponding mutable slice, marked `Preinitialized` so the default skipped-row initializer
// leaves it untouched. Every in-bounds index therefore names one distinct initialized polygon.
// The sink remains safe to finish or drop after any row prefix.
unsafe impl OutputSink for PolygonSink {
    type Params = ();
    type Rows<'a> = Preinitialized<&'a mut [GeoPolygon<f64>]>;
    type Row<'a> = &'a mut GeoPolygon<f64>;
    type WriteToken = ();

    fn storage_dtype((): &Self::Params) -> DType {
        polygon_storage_dtype(Dimension::Xy, Nullability::NonNullable)
    }

    fn with_capacity(
        rows: usize,
        (): &Self::Params,
        allocator: &BufferAllocatorRef,
    ) -> VortexResult<Self> {
        Ok(Self {
            polygons: vec![empty_polygon(); rows],
            allocator: allocator.clone(),
        })
    }

    fn rows(&mut self) -> Self::Rows<'_> {
        Preinitialized(self.polygons.as_mut_slice())
    }

    unsafe fn row_unchecked<'a>(rows: &'a mut Self::Rows<'_>, index: usize) -> Self::Row<'a> {
        // SAFETY: required by this method's contract.
        unsafe { rows.0.get_unchecked_mut(index) }
    }

    unsafe fn finish(self) -> VortexResult<ArrayRef> {
        build_polygon_storage(&self.polygons, &self.allocator)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::arrays::ScalarFnArray;
    use vortex_error::VortexResult;

    use crate::scalar_fn::contains::SpatialContains;
    use crate::scalar_fn::distance::SpatialDistance;
    use crate::scalar_fn::intersects::SpatialIntersects;
    use crate::test_harness::point_column_with_crs;

    type BinaryGeometryFn = fn(ArrayRef, ArrayRef) -> VortexResult<ScalarFnArray>;

    fn point(crs: Option<&str>) -> VortexResult<ArrayRef> {
        point_column_with_crs(vec![0.0], vec![0.0], crs)
    }

    #[rstest]
    fn rejects_different_crs(
        #[values(
            SpatialDistance::try_new,
            SpatialIntersects::try_new,
            SpatialContains::try_new
        )]
        binary_fn: BinaryGeometryFn,
        #[values(
            (Some("EPSG:4326"), Some("EPSG:32633")),
            (Some("EPSG:4326"), None),
            (None, Some("EPSG:32633")),
            (Some(""), None)
        )]
        crs: (Option<&str>, Option<&str>),
    ) -> VortexResult<()> {
        let error = binary_fn(point(crs.0)?, point(crs.1)?)
            .expect_err("operands in different coordinate reference systems");
        assert!(
            error
                .to_string()
                .contains("different coordinate reference systems"),
            "{error}"
        );
        Ok(())
    }

    #[rstest]
    fn accepts_common_crs(
        #[values(
            SpatialDistance::try_new,
            SpatialIntersects::try_new,
            SpatialContains::try_new
        )]
        binary_fn: BinaryGeometryFn,
        #[values(
            (Some("EPSG:4326"), Some("EPSG:4326")),
            (None, None)
        )]
        crs: (Option<&str>, Option<&str>),
    ) -> VortexResult<()> {
        binary_fn(point(crs.0)?, point(crs.1)?)?;
        Ok(())
    }
}
