# JSONBench benchmark

[JSONBench](https://github.com/ClickHouse/JSONBench) is ClickHouse's benchmark for analytics
over semi-structured data: Bluesky firehose events, one JSON document per row. This suite
stores each document in a single Variant column, `data`, of the table `bluesky`, and runs
JSONBench's five queries. It is the main workload for the Vortex Variant type.

The harness lives in [`src/jsonbench`](../src/jsonbench).

## Data

`data-gen` downloads the gzipped NDJSON source files and parses them into Parquet files with a
[Parquet Variant](https://github.com/apache/parquet-format/blob/master/VariantEncoding.md)
column. The Vortex files are converted from that Parquet, like every other suite, and hold the
column as a Vortex `Variant` in the Parquet Variant encoding.

Set `--opt scale-factor=N` to read N million-row files. The default is 1.
Some files contain malformed JSON, invalid UTF-8 or documents that exceed the
Variant parser's nesting limit. The loader skips those documents and logs the
number skipped per file. Use the same rows when comparing query results across engines.

The source files are shared in `data/jsonbench/json`. Each layout version, scale,
shredding mode and row group size has a separate directory for generated files.
Parquet uses the suite's standard zstd level 3 settings and defaults to 122,880 rows
per row group. Use `--opt row-group-rows=1048576` for the S3 layout.

Choose a layout with `--opt shredding=<mode>`.

| Mode | Parquet typed fields | Vortex typed fields |
| --- | --- | --- |
| `none` | None | None |
| `partial` | `kind`, `did`, `time_us` | Same as Parquet |
| `query-fields` | All five query fields, adding `commit.collection` and `commit.operation` | Same as Parquet |
| `inferred` (default) | None | Writer infers fields from a bounded sample |
| `hybrid` | None | Writer pins `time_us` and `commit.collection`, skips `commit.record` and infers the rest |

Use the first three modes for comparisons between formats with the same typed fields.
Compare Vortex across modes to measure how much the writer gains from automatic
selection and how close it gets to a schema chosen with knowledge of the queries.
A Vortex-to-Parquet ratio in `inferred` or `hybrid` also includes the benefit of shredding.

## Queries

Variant access has no SQL syntax that both engines accept, so each engine has its own file in
[`jsonbench/`](./jsonbench). The queries are numbered from Q0 in file order, and return the
same rows on both engines.

- [`datafusion.sql`](./jsonbench/datafusion.sql) calls `try_variant_get(data, '$.path', type)`. This
  is the signature of [datafusion-variant](https://github.com/datafusion-contrib/datafusion-variant),
  which has no release for the DataFusion and Arrow versions Vortex builds against. Until it
  does, `datafusion-bench` registers its own function with that signature, on the same
  `parquet-variant-compute` kernel.
- [`duckdb.sql`](./jsonbench/duckdb.sql) uses DuckDB's native `VARIANT` type, with field
  access as `data.commit.collection::VARCHAR`.

## Engines and formats

| Engine | Parquet | Vortex | Vortex Compact | DuckDB |
| --- | --- | --- | --- | --- |
| DataFusion | yes | yes | yes | |
| DuckDB | yes | no | no | yes |

DuckDB cannot read the Vortex files yet: the Vortex DuckDB extension has no export from a
Vortex Variant to a DuckDB `VARIANT`. The `duckdb` format needs a `duckdb` CLI with the
`VARIANT` type (1.5 or later) on `PATH`.

## Performance

JSONBench enables the unstable `vortex.variant` layout. A complete shredded path can be read
from its typed column. If any row in a layout run has a residual value for that path, the
reader also consults the core Variant storage.

Both automatic modes use the production writer. It samples up to 1,024 rows across
input chunks, subject to the writer's buffer limit. Inference selects up to 64 leaves
within four object levels. Candidates must have a single type across non-null values
and occur in at least 1% of valid sampled rows. Coverage ranks first, then shorter values.
Pinned fields count toward the budget. Lists and mixed types stay in residual storage
unless explicitly selected.

The writer preserves numeric widths. If Arrow would change an integer's width or
convert a scale-zero decimal to an integer, the row stays in residual storage.
A run with such rows can require extra reads. Record file size and conversion time
alongside query times. With debug logging enabled, data generation reports the sample
size and selected schema, plus the output bytes, row count and conversion time per file.
Compare Q0 and Q1 (string fields) separately from Q2 to Q4
(which also read the timestamp).

Use the V2 scan, which `vx-bench` selects for JSONBench. Pass `--scan-v1 false` when
invoking `datafusion-bench` directly. Timings from the earlier benchmark-specific
writer do not describe this implementation.

## Running locally

```bash
vx-bench run jsonbench --engine datafusion --format parquet,vortex,vortex-compact
vx-bench run jsonbench --engine datafusion --format vortex,vortex-compact --opt shredding=hybrid
vx-bench run jsonbench --engine datafusion --format parquet,vortex --opt shredding=query-fields
vx-bench run jsonbench --engine datafusion --format parquet,vortex --opt shredding=partial
vx-bench run jsonbench --engine datafusion --format parquet,vortex --opt shredding=none
vx-bench run jsonbench --engine duckdb --format parquet,duckdb
```
