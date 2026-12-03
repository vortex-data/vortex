# DuckDB

Vortex [extension](https://duckdb.org/docs/stable/core_extensions/vortex) is
available on Linux and macOS from DuckDB 1.4.2 and on Windows from DuckDB 2.0.

## Setup

```sql
INSTALL vortex; LOAD vortex;
```

## Reading files

```sql
SELECT * FROM 'data.vortex';

# alternative syntax
SELECT * FROM read_vortex('data.vortex');

# globbing is also supported
SELECT * FROM 'foo/*.vortex';

# you can pass lists of files
SELECT * FROM read_vortex(['1.vortex', '2.vortex']);

# hive_partitioning is supported.
# assuming folder structure data/year=2000/1.vortex, data/year=2001/2.vortex
SELECT * FROM 'data/*/*.vortex';

# alternative syntax supports hive_partitioning, filename, and allow_empty
# parameters
SELECT * FROM read_vortex(['1.vortex', '2.vortex'], filename = true);
```

## Writing files

```sql
COPY (SELECT * FROM my_table) TO 'output.vortex';
# you can also get file statistics
COPY (SELECT * FROM my_table) TO 'output.vortex' (FORMAT vortex, RETURN_STATS)
```

Make sure to call `LOAD vortex` before writing any files. Duckdb writes CSV
files by default, so if Vortex extension wasn't loaded prior to `COPY`,
`output.vortex` will be a CSV file. If you want to prevent this from happening,
you can use `COPY ... TO 'output.vortex' (FORMAT vortex)` syntax instead which
will fail if Vortex is not loaded.

## Infinite dates and timestamps

:::{warning}
DuckDB reads two finite Vortex timestamps as `infinity` and `-infinity`, and it writes its own
infinities to Vortex as those same finite timestamps. The same applies to dates. Query results
such as `isfinite(ts)` and casts to `VARCHAR` change without an error.
:::

DuckDB stores a timestamp as a 64-bit integer count of seconds, milliseconds, microseconds, or
nanoseconds since the Unix epoch, and a date as a 32-bit integer count of days. It reserves the
largest value of each integer type and its negation as markers for `infinity` and `-infinity`.
Vortex timestamps and dates have no infinity, like those in Arrow and Parquet, so the same
integers are ordinary finite values in Vortex.

The Vortex extension passes the stored integers through unchanged in both directions, which
matches how DuckDB reads Arrow and Parquet. The affected values are:

| Type      | Vortex storage | Read by DuckDB as `infinity` | Read by DuckDB as `-infinity` |
| --------- | -------------- | ---------------------------- | ----------------------------- |
| Timestamp | `i64`          | `9223372036854775807`        | `-9223372036854775807`        |
| Date      | `i32`          | `2147483647`                 | `-2147483647`                 |

The timestamp values are the same for every time unit, with or without a time zone. For example,
`pandas.Timestamp.max` is `2262-04-11 23:47:16.854775807`, the largest nanosecond timestamp.
DuckDB reads that value from a Vortex file as `infinity`, so `isfinite(ts)` returns `false`, while
Vortex reads the same file back as the original finite timestamp. In the other direction, a `COPY`
of `'infinity'::TIMESTAMP_NS` stores that same integer, so any other reader of the file sees a
finite timestamp in 2262 instead of an infinity.

## Python client

```python
import duckdb

duckdb.sql("INSTALL vortex")
duckdb.sql("LOAD vortex")

result = duckdb.sql("SELECT * FROM 'data.vortex' WHERE age > 30")
result.show()
```

## Object storage secrets

Vortex does not use DuckDB's secret storage. It uses environment variables via
[`object_store`](https://docs.rs/object_store/latest/object_store) instead.

If you want to read or write from an [S3
bucket](https://docs.rs/object_store/latest/object_store/aws/struct.AmazonS3Builder.html),
set the following variables:

```sh
export AWS_ACCESS_KEY_ID="your_access_key"
export AWS_SECRET_ACCESS_KEY="your_secret_key"
export AWS_REGION="your_bucket_region"
```

For [Google Cloud Storage](https://docs.rs/object_store/latest/object_store/gcp/struct.GoogleCloudStorageBuilder.html),
use a key file variable:

```sh
export GOOGLE_APPLICATION_CREDENTIALS="my service account JSON key file"
```

For [Azure Blob Storage](https://docs.rs/object_store/latest/object_store/azure/struct.MicrosoftAzureBuilder.html),
use

```sh
export AZURE_STORAGE_ACCOUNT="my account"
export AZURE_STORAGE_KEY="my key"
```
