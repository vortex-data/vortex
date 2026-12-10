# vortex-spatial

This crate is where Vortex's spatial support lives. It defines GeoArrow-compatible geometry types backed by regular Vortex arrays. It also contains the spatial compute functions and chunk-pruning rules used by the DuckDB integration.

The format is still experimental. Spatial fields written today use the draft
`spatial2026.08.0` edition, which may change before it is frozen. Any session that reads or writes these fields must be initialized with this crate.

## How geometry is stored

A native geometry column is an extension array. The extension dtype says what the values mean, and the storage is made from normal Vortex structs and lists:

| Vortex dtype | GeoArrow type | Storage |
| --- | --- | --- |
| `vortex.st.point` | `geoarrow.point` | `Struct<x, y[, z][, m]>` |
| `vortex.st.linestring` | `geoarrow.linestring` | `List<coordinate>` |
| `vortex.st.multipoint` | `geoarrow.multipoint` | `List<coordinate>` |
| `vortex.st.polygon` | `geoarrow.polygon` | `List<List<coordinate>>` |
| `vortex.st.multilinestring` | `geoarrow.multilinestring` | `List<List<coordinate>>` |
| `vortex.st.multipolygon` | `geoarrow.multipolygon` | `List<List<List<coordinate>>>` |
| `vortex.st.box` | `geoarrow.box` | `Struct<xmin, ymin[, ...], xmax, ymax[, ...]>` |
| `vortex.st.wkb` | `geoarrow.wkb` | `Binary` |

Coordinates are stored as separate, non-nullable `f64` fields named `x`, `y`, and optionally `z` or `m`. Nullability belongs to the geometry row. `SpatialMetadata` stores the coordinate reference system (CRS) string.

## Setting up a session

Call `initialize` before using spatial data with a session:

```rust
use vortex_session::VortexSession;
let session = VortexSession::empty();
vortex_spatial::initialize(&session);
```

This registers the geometry dtypes, Arrow converters, scalar functions, AABB statistic, pruning rules, and spatial edition. It is safe to call more than once. The DuckDB, JNI, and benchmark sessions already call it during setup.

## Compute functions

Spatial functions are lazy: applying one creates a `ScalarFnArray`, and the work happens when that array is executed. Binary functions accept constants as well as columns, and the two operands do not need to have the same geometry type.

| Function | Input | Output | Notes |
| --- | --- | --- | --- |
| `vortex.st.area` | any native geometry | `f64` | Unsigned planar area |
| `vortex.st.collect` | `List<Point>`, `List<LineString>`, or `List<Polygon>` | matching multi-geometry | Collects within each row; it is not an aggregate |
| `vortex.st.contains` | two native geometries | `bool` | OGC containment; argument order matters |
| `vortex.st.convex_hull` | `MultiPoint` | `Polygon` | Two-dimensional convex hull |
| `vortex.st.distance` | two native geometries | `f64` | Euclidean distance |
| `vortex.st.envelope` | any native geometry | `Box` | Two-dimensional bounding box |
| `vortex.st.intersects` | two native geometries | `bool` | Boundary contact counts as intersection |
| `vortex.st.length` | `LineString` or `MultiLineString` | `f64` | Euclidean length |
| `vortex.st.make_line` | two `Point` values | `LineString` | Keeps the points in argument order |

Null geometry arguments produce null results. `collect` also ignores null elements inside a valid list row, matching DuckDB.

Most functions that need a general geometry algorithm use the row-function adapters in `src/scalar_fn/row.rs`. They decode valid rows to `geo_types` and call the `geo` implementation. `length`, `envelope`, `make_line`, and `collect` work directly on the nested Vortex arrays. Use the structural path when it avoids unnecessary decoding or needs to preserve extra ordinates; otherwise, the row-function path is simpler.

Avoid per-row `scalar_at` or validity lookups in either path. Materialize coordinates, offsets, and validity once for the batch.

## File statistics and chunk pruning

`GeometryAabb` computes the two-dimensional axis-aligned bounding box (AABB) of a geometry column. Spatial initialization registers the aggregate and pruning rules. Writers explicitly choose whether to record AABB statistics at the file level, in zone maps, or both; neither records them by default.

To record file-wide bounds, enable nested statistics and include `GeometryAabb` in the requested aggregates:

```rust
use vortex_aggregates::null_count::NullCount;
use vortex_array::aggregate_fn::{AggregateFnVTableExt, EmptyOptions};
use vortex_file::WriteOptionsSessionExt;
use vortex_spatial::aggregate_fn::GeometryAabb;
# let session = vortex_session::VortexSession::empty();

vortex_spatial::initialize(&session);
let options = session
    .write_options()
    .include_nested_statistics()
    .with_file_statistics(vec![
        GeometryAabb.bind(EmptyOptions),
        NullCount.bind(EmptyOptions),
    ]);
```

`with_file_statistics` replaces the default list, so include any other aggregates the application needs. File statistics accumulate the box across incoming batches and store it in the footer independently of zone maps. Consumers select the column with `FileStatistics::get_by_path` and request `GeometryAabb.bind(EmptyOptions)` from its `AggregateStats`. The value is a native `geoarrow.box`. Null geometries contribute no extent. Empty geometries and `NaN` coordinates can widen the bounds to the whole plane to keep pruning conservative. The legacy file statistics format cannot store geometry bounds, so `include_nested_statistics()` is required.

For zone bounds, explicitly set the aggregates of the geometry column's zone map in `ZonedLayoutOptions`:

```rust
use std::num::NonZeroU32;

use vortex_aggregates::null_count::NullCount;
use vortex_array::aggregate_fn::{AggregateFnVTableExt, EmptyOptions};
use vortex_array::dtype::FieldPath;
use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_spatial::aggregate_fn::GeometryAabb;

let zone_len = NonZeroU32::new(8192).unwrap();
let options = ZonedLayoutOptions::default().override_zone_maps_for_field(
    FieldPath::from_name("geometry"),
    [ZoneMapOptions::new(
        zone_len,
        [GeometryAabb.bind(EmptyOptions), NullCount.bind(EmptyOptions)],
    )],
);
```

Pass these options to `ZonedStrategy::new`. Its input chunks need not line up with the zones. For a geometry field in a table, attach that strategy with `WriteStrategyBuilder::with_field_writer` and pass the built strategy to `with_strategy`. This aggregate list replaces the zone defaults for the column, and a write fails if an aggregate has no state for the column's dtype. To set the zone maps of every geometry column by dtype, without naming field paths, use `override_zone_maps_for_type` or `override_default_zone_maps_with`. The [containment tests](src/prune/contains.rs) show how to write a file with zone bounds and use them to prune zones.

On reads, initialize the spatial extension on the reader's session as well. Filters passed to `VortexFile::scan` automatically use the registered pruning rules and available file or zone statistics. Registering a compute function does not give it a pruning rule. The current spatial rules support:

- positive `ST_Intersects(geometry_column, constant_geometry)` filters when the boxes are disjoint;
- positive `ST_Contains(geometry_column, constant_geometry)` filters when the file or zone box cannot cover the constant's box;
- positive `ST_Contains(constant_geometry, geometry_column)` filters (equivalently `ST_Within(geometry_column, constant_geometry)`) when the boxes are disjoint;
- `<`, `<=`, `>`, and `>=` comparisons on
  `ST_Distance(geometry_column, constant_geometry)` using box-distance bounds.

These rules accept a native geometry column at the scope root or through a nested field path, with the constant on either side of the spatial function. They do not infer bounds through arbitrary function calls or support spatial joins.

These proofs are conservative: only a proof that no row can match skips a file or zone. Missing AABB statistics supply no such proof, and box overlap alone never proves that two geometries intersect.

Containment is directional. A file or zone box that extends outside a constant's box may still contain rows within that constant, so that alone cannot prune `ST_Within`. Box coverage does not prove geometry containment either; `NOT ST_Contains` and `NOT ST_Within` have no spatial pruning proof.

The same rules work with file-level AABB statistics, including nested geometry fields. To record file bounds, use `include_nested_statistics().with_file_statistics(...)` with `GeometryAabb.bind(EmptyOptions)` in the aggregate list. This replaces the default file aggregate list. The [containment pruning tests](src/prune/contains.rs) exercise file pruning without zone maps and zone pruning without file statistics.

## Interoperability and limits

Arrow import and export use the standard GeoArrow extension names and preserve CRS metadata. Native import only supports separated coordinates; interleaved GeoArrow arrays are rejected.

DuckDB uses WKB for general geometry values. Its Vortex expression lowering converts supported WKB constants to native scalars and pushes `ST_Contains`, `ST_Within`, `ST_Distance`, and `ST_Intersects` into a Vortex scan. `ST_Within(a, b)` lowers to `ST_Contains(b, a)` and shares its compute and pruning implementation.

Some important limits:

- Geometry calculations are planar. The crate does not transform coordinates or apply geodesic corrections based on the CRS.
- Geometry calculations use `x` and `y`. Structural operations can preserve `z` and `m`: `ST_Collect` reuses the input storage, and `ST_MakeLine` preserves and promotes point dimensions.
- There is no native `GeometryCollection` or mixed-geometry union type so far.
- WKB columns cannot be passed to the native compute functions or AABB pruning.
- AABB statistics prune files and zones; they are not a spatial index or spatial-join implementation.

When adding a serialized dtype or statistic, register it in `initialize` and add it to `src/editions.rs`.

## Tests and benchmarks

```bash
cargo nextest run -p vortex-spatial
cargo test --doc -p vortex-spatial
```

Each compute-function family has a focused benchmark under `benches/`. For example:

```bash
cargo bench -p vortex-spatial --bench distance
```

The extension types follow the type and metadata model from the
[GeoArrow project](https://github.com/geoarrow/geoarrow-rs).
