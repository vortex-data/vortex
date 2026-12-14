// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared test helpers for the spatial extension types.

#[cfg(test)]
use geo::Geometry;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
#[cfg(test)]
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
#[cfg(test)]
use wkb::writer::WriteOptions;

use crate::extension::LineString;
use crate::extension::MultiLineString;
use crate::extension::MultiPoint;
use crate::extension::MultiPolygon;
use crate::extension::Point;
use crate::extension::Polygon;
use crate::extension::Rect;
use crate::extension::SpatialMetadata;
use crate::extension::coordinate::Coordinate;
use crate::extension::coordinate::Dimension;
use crate::extension::coordinate::coordinate_from_struct;
#[cfg(test)]
use crate::extension::native_geometry_scalar_from_wkb;

/// A fresh session with the spatial types, functions, and pruning rules registered.
pub fn spatial_session() -> VortexSession {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
}

/// The WGS 84 (`EPSG:4326`) metadata tagged onto the 2D test geometry columns.
fn wgs84() -> SpatialMetadata {
    SpatialMetadata::new(Some("EPSG:4326".to_string())).with_dimension(Dimension::Xy)
}

/// A constant native geometry with the same CRS as the 2D test columns.
#[cfg(test)]
pub(crate) fn geometry_constant(geometry: &Geometry, len: usize) -> VortexResult<ArrayRef> {
    let mut bytes = Vec::new();
    wkb::writer::write_geometry(&mut bytes, geometry, &WriteOptions::default())
        .map_err(|e| vortex_err!("writing WKB failed: {e}"))?;

    let session = VortexSession::empty();
    let scalar = native_geometry_scalar_from_wkb(&bytes, wgs84().get_crs(), &session)?
        .ok_or_else(|| vortex_err!("unsupported geometry type"))?;

    Ok(ConstantArray::new(scalar, len).into_array())
}

/// A coordinate `Struct<x, y>` over the parallel x/y buffers.
fn xy_struct(xs: Vec<f64>, ys: Vec<f64>) -> VortexResult<ArrayRef> {
    Ok(StructArray::from_fields(&[
        ("x", PrimitiveArray::from_iter(xs).into_array()),
        ("y", PrimitiveArray::from_iter(ys).into_array()),
    ])?
    .into_array())
}

/// A list offset as `i32`.
fn offset(n: usize) -> VortexResult<i32> {
    i32::try_from(n).map_err(|_| vortex_err!("geometry offset overflow"))
}

/// Wrap `elements` — built from `rows` flattened one level — in a non-nullable `List` with one
/// entry per row.
fn nest<T>(rows: &[Vec<T>], elements: ArrayRef) -> VortexResult<ArrayRef> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let mut offsets = vec![0i32];
    let mut len = 0usize;
    for row in rows {
        len += row.len();
        offsets.push(offset(len)?);
    }
    Ok(ListArray::try_new(
        elements,
        PrimitiveArray::from_iter(offsets).into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array())
}

/// `List<Struct<x, y>>` storage: one list of `(x, y)` vertices per row.
fn vertex_lists(rows: &[Vec<(f64, f64)>]) -> VortexResult<ArrayRef> {
    let (xs, ys) = rows.iter().flatten().copied().unzip();
    nest(rows, xy_struct(xs, ys)?)
}

/// `List<List<Struct<x, y>>>` storage: one list of vertex lists per row.
fn vertex_list_lists(rows: &[Vec<Vec<(f64, f64)>>]) -> VortexResult<ArrayRef> {
    let inner: Vec<Vec<(f64, f64)>> = rows.iter().flatten().cloned().collect();
    nest(rows, vertex_lists(&inner)?)
}

/// Wrap 2D `storage` in the geometry extension type `V` (CRS `EPSG:4326`).
fn spatial_column<V: ExtVTable<Metadata = SpatialMetadata> + Default>(
    storage: ArrayRef,
) -> VortexResult<ArrayRef> {
    spatial_column_with_metadata::<V>(wgs84(), storage)
}

/// Wrap `storage` in the geometry extension type `V` with `metadata`.
fn spatial_column_with_metadata<V: ExtVTable<Metadata = SpatialMetadata> + Default>(
    metadata: SpatialMetadata,
    storage: ArrayRef,
) -> VortexResult<ArrayRef> {
    let dtype = ExtDType::<V>::try_new(metadata, storage.dtype().nullability())?;
    Ok(ExtensionArray::try_new(dtype.erased(), storage)?.into_array())
}

/// A `Point` column over the given x/y coordinates, stored as `Struct<x, y>`.
pub fn point_column(xs: Vec<f64>, ys: Vec<f64>) -> VortexResult<ArrayRef> {
    spatial_column::<Point>(xy_struct(xs, ys)?)
}

/// A `Point` column over the given x/y coordinates in coordinate reference system `crs`.
pub fn point_column_with_crs(
    xs: Vec<f64>,
    ys: Vec<f64>,
    crs: Option<&str>,
) -> VortexResult<ArrayRef> {
    let metadata = SpatialMetadata::new(crs.map(str::to_owned)).with_dimension(Dimension::Xy);
    spatial_column_with_metadata::<Point>(metadata, xy_struct(xs, ys)?)
}

/// A nullable `Point` column: `None` rows are null. Null rows carry placeholder coordinates in
/// storage that the spatial kernels must never decode (they filter nulls before decoding).
pub fn nullable_point_column(points: Vec<Option<(f64, f64)>>) -> VortexResult<ArrayRef> {
    let len = points.len();
    let valid = points.iter().map(Option::is_some);
    let xs = points.iter().map(|p| p.map_or(0.0, |(x, _)| x));
    let ys = points.iter().map(|p| p.map_or(0.0, |(_, y)| y));
    let storage = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            PrimitiveArray::from_iter(xs).into_array(),
            PrimitiveArray::from_iter(ys).into_array(),
        ],
        len,
        Validity::from_iter(valid),
    )?
    .into_array();
    spatial_column::<Point>(storage)
}

/// A `LineString` column: each line a list of `(x, y)` vertices, stored as `List<Struct<x, y>>`.
pub fn linestring_column(lines: Vec<Vec<(f64, f64)>>) -> VortexResult<ArrayRef> {
    spatial_column::<LineString>(vertex_lists(&lines)?)
}

/// A `MultiPoint` column: each row a list of `(x, y)` points, stored as `List<Struct<x, y>>`.
pub fn multipoint_column(points: Vec<Vec<(f64, f64)>>) -> VortexResult<ArrayRef> {
    spatial_column::<MultiPoint>(vertex_lists(&points)?)
}

/// A `Polygon` column: each polygon a list of rings, each ring a list of `(x, y)` vertices,
/// stored as `List<List<Struct<x, y>>>`.
pub fn polygon_column(polygons: Vec<Vec<Vec<(f64, f64)>>>) -> VortexResult<ArrayRef> {
    spatial_column::<Polygon>(vertex_list_lists(&polygons)?)
}

/// A `MultiLineString` column: each row a list of lines, stored as `List<List<Struct<x, y>>>`.
pub fn multilinestring_column(multilines: Vec<Vec<Vec<(f64, f64)>>>) -> VortexResult<ArrayRef> {
    spatial_column::<MultiLineString>(vertex_list_lists(&multilines)?)
}

/// One multipolygon: polygons → rings → `(x, y)` vertices.
pub type MultiPolygonRings = Vec<Vec<Vec<(f64, f64)>>>;

/// A `MultiPolygon` column, stored as `List<List<List<Struct<x, y>>>>`.
pub fn multipolygon_column(multipolygons: Vec<MultiPolygonRings>) -> VortexResult<ArrayRef> {
    let polygons: Vec<Vec<Vec<(f64, f64)>>> = multipolygons.iter().flatten().cloned().collect();
    spatial_column::<MultiPolygon>(nest(&multipolygons, vertex_list_lists(&polygons)?)?)
}

/// A nullable `MultiPolygon` column: `None` rows are null (an empty-list placeholder in storage).
pub fn nullable_multipolygon_column(
    multipolygons: Vec<Option<MultiPolygonRings>>,
) -> VortexResult<ArrayRef> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let rows: Vec<MultiPolygonRings> = multipolygons
        .iter()
        .map(|row| row.clone().unwrap_or_default())
        .collect();
    let polygons: Vec<Vec<Vec<(f64, f64)>>> = rows.iter().flatten().cloned().collect();
    let mut offsets = vec![0i32];
    let mut len = 0usize;
    for row in &rows {
        len += row.len();
        offsets.push(offset(len)?);
    }
    let storage = ListArray::try_new(
        vertex_list_lists(&polygons)?,
        PrimitiveArray::from_iter(offsets).into_array(),
        Validity::from_iter(multipolygons.iter().map(Option::is_some)),
        &mut ctx,
    )?
    .into_array();
    spatial_column::<MultiPolygon>(storage)
}

/// A 2D `Rect` (`geoarrow.box`) column over `(xmin, ymin, xmax, ymax)` boxes, stored as
/// `Struct<xmin, ymin, xmax, ymax>`.
pub fn rect_column(boxes: Vec<(f64, f64, f64, f64)>) -> VortexResult<ArrayRef> {
    let field = |select: fn(&(f64, f64, f64, f64)) -> f64| {
        PrimitiveArray::from_iter(boxes.iter().map(select)).into_array()
    };
    let storage = StructArray::from_fields(&[
        ("xmin", field(|b| b.0)),
        ("ymin", field(|b| b.1)),
        ("xmax", field(|b| b.2)),
        ("ymax", field(|b| b.3)),
    ])?
    .into_array();
    spatial_column::<Rect>(storage)
}

/// A nullable 2D `Rect` (`geoarrow.box`) column: `None` rows are null boxes (placeholder ordinates
/// in storage). Tagged with default metadata, matching the `GeometryAabb` stat output.
pub fn nullable_rect_column(boxes: Vec<Option<(f64, f64, f64, f64)>>) -> VortexResult<ArrayRef> {
    nullable_rect_column_with_metadata(SpatialMetadata::default(), boxes)
}

/// A nullable 2D `Rect` column like [`nullable_rect_column`], in the WGS 84 CRS of the other test
/// geometry columns, matching the `envelope` scalar fn output over them.
pub fn nullable_wgs84_rect_column(
    boxes: Vec<Option<(f64, f64, f64, f64)>>,
) -> VortexResult<ArrayRef> {
    nullable_rect_column_with_metadata(SpatialMetadata::new(wgs84().crs), boxes)
}

/// A nullable 2D `Rect` column with `metadata`; see [`nullable_rect_column`].
fn nullable_rect_column_with_metadata(
    metadata: SpatialMetadata,
    boxes: Vec<Option<(f64, f64, f64, f64)>>,
) -> VortexResult<ArrayRef> {
    let len = boxes.len();
    let field = |select: fn(&(f64, f64, f64, f64)) -> f64| {
        PrimitiveArray::from_iter(boxes.iter().map(|b| b.as_ref().map_or(0.0, select))).into_array()
    };
    let storage = StructArray::try_new(
        FieldNames::from(["xmin", "ymin", "xmax", "ymax"]),
        vec![
            field(|b| b.0),
            field(|b| b.1),
            field(|b| b.2),
            field(|b| b.3),
        ],
        len,
        Validity::from_iter(boxes.iter().map(Option::is_some)),
    )?
    .into_array();
    let ext = ExtDType::<Rect>::try_new(
        metadata.with_dimension(Dimension::Xy),
        Nullability::Nullable,
    )?;
    Ok(ExtensionArray::try_new(ext.erased(), storage)?.into_array())
}

/// Decode a `Coordinate` from an extension-typed point scalar (unwrapped to its coordinate
/// storage) or a bare coordinate `Struct` scalar — used to read back a single point in assertions.
pub fn coordinate_from_scalar(scalar: &Scalar) -> VortexResult<Coordinate> {
    match scalar.as_extension_opt() {
        Some(ext_scalar) => coordinate_from_struct(&ext_scalar.to_storage_scalar()),
        None => coordinate_from_struct(scalar),
    }
}
