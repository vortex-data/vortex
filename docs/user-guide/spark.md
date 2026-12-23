# Spark

Vortex provides a Spark file data source for reading and writing Vortex files. Choose the
artifact matching both the Spark and Scala versions in the application:

| Artifact                           | Spark          | Scala |
|------------------------------------|----------------|-------|
| `dev.vortex:vortex-spark-3.5_2.12` | 3.5.x          | 2.12  |
| `dev.vortex:vortex-spark-3.5_2.13` | 3.5.x          | 2.13  |
| `dev.vortex:vortex-spark-4.0_2.13` | 4.0.x to 4.3.x | 2.13  |
| `dev.vortex:vortex-spark-4.1_2.13` | 4.1.x to 4.3.x | 2.13  |
| `dev.vortex:vortex-spark-4.2_2.13` | 4.2.x to 4.3.x | 2.13  |

Use the `all` classifier JAR. It bundles the Vortex JNI bindings, native libraries for Linux
(x86_64 and aarch64), macOS (aarch64), and Windows (x86_64), and relocated Arrow, Guava, and
Jackson dependencies that avoid conflicts with Spark. The unclassified thin JAR is not usable by
itself because it references relocated classes that only ship in the `all` JAR.

## Installation

Pass the classified JAR to `spark-shell`, `spark-submit`, or `pyspark` with `--jars`. For
example, for connector version `VERSION`:

```shell
spark-shell --jars https://repo1.maven.org/maven2/dev/vortex/vortex-spark-4.0_2.13/VERSION/vortex-spark-4.0_2.13-VERSION-all.jar
```

Or configure the JAR on a PySpark session:

```python
spark = (
    SparkSession.builder
    .config("spark.jars", "/path/to/vortex-spark-4.0_2.13-VERSION-all.jar")
    .getOrCreate()
)
```

```{note}
Spark's `--packages` option cannot select the `all` classifier. It resolves the thin JAR,
which fails at runtime with `NoClassDefFoundError: dev/vortex/relocated/...` because the
relocated dependencies are only in the classified JAR.
```

For a JVM build, specify the classifier explicitly.

Gradle (Kotlin):

```kotlin
implementation("dev.vortex:vortex-spark-4.0_2.13:VERSION:all")
```

Maven:

```xml
<dependency>
    <groupId>dev.vortex</groupId>
    <artifactId>vortex-spark-4.0_2.13</artifactId>
    <version>VERSION</version>
    <classifier>all</classifier>
</dependency>
```

The connector registers itself as `vortex`; no session extension or catalog configuration is
required.

### Session Extensions

The optional session extensions add an optimizer rule for dynamic pruning:

```shell
spark-shell --conf spark.sql.extensions=dev.vortex.spark.VortexSparkSessionExtensions
```

The rule drops each dynamic pruning filter whose filtering plan holds dynamic pruning filters of
its own. Without the rule, a common table expression joined with itself makes the query plan grow
exponentially with the depth of the joins. A dynamic pruning filter only skips rows that the join
drops, so the result does not change.

## Reading Vortex Files

Read a file, directory, or set of paths with the DataFrame API:

```java
Dataset<Row> df = spark.read()
    .format("vortex")
    .load("/path/to/data");
```

Spark's file-source framework provides recursive file listing, split bin-packing, Hive-style
partition discovery and pruning, and the standard `pathGlobFilter` and
`recursiveFileLookup` options. As with other Spark file formats, hidden files whose names begin
with `_` or `.` are ignored. Vortex files are not split internally, and only required columns
are read.

Only files that end with `.vortex` belong to a Vortex dataset. Writes produce that extension.
Reads skip every other file in the dataset's directories. If a path holds files but none of them
is a Vortex file, schema inference fails.

### Schema Inference and Merging

The schema of a dataset is the merge of every file's footer schema, so a column added by a later
write is part of the dataset and the files written before it read as null. A field that only some
files carry is nullable in the merged schema.

Merging reads one footer per file on the driver before the job starts. Set `vortex.mergeSchema` to
`false` to read a single footer and let one file's schema stand for the whole dataset, which is
worth doing for a large dataset of uniform files. Passing an explicit `.schema(...)` skips
inference altogether.

Only top-level columns are merged. A struct column that gained or lost a field cannot be merged,
because the reader projects a struct as the file stores it and cannot widen one file's struct to
match another's; inference fails and names the field. Two files that give the same column
different types fail the same way.

### Filter Pushdown

Comparisons (`=`, `<=>`, `<>`, `>`, `>=`, `<`, `<=`), `IS NULL`, `IS NOT NULL`, `IN`, the string
predicates `STARTS_WITH`, `ENDS_WITH`, and `CONTAINS`, a bare boolean column, and `AND`, `OR`,
and `NOT` combinations of them can be pushed into the Vortex scan. Spark evaluates the other
filters after the scan. Nested filter pushdown through the V1 fallback also requires `vortex` in
`spark.sql.optimizer.nestedPredicatePushdown.supportedFileSources`. A filter reading a column
that some file does not carry is evaluated by Spark above the scan rather than pushed into that
file.

`COUNT(*)` without data filters is computed from file footers. Spark combines the partial count
from each file, including counts grouped by partition columns. Footer row counts also feed
Spark's scan statistics unless `vortex.stats.rowCount` is disabled.

### Subquery Merging

Spark merges scalar subqueries that read the same table with the same filters into one scan, as
in TPC-DS q9. On the V2 path, each subquery has its own scan of only the columns it reads, so
Spark cannot merge the subqueries and reads the table once for each of them.

The Vortex session extensions let Spark merge them. Before Spark merges subqueries, an optimizer
rule changes the Vortex scans that differ only in their columns to read the union of their
columns. After the merge, a second rule changes each scan that Spark did not merge back to its own
columns. Subqueries with different filters stay separate scans, as on the V1 path.

## Writing Vortex Files

```java
df.write()
    .format("vortex")
    .mode(SaveMode.Overwrite)
    .save("/path/to/output");
```

Spark's commit protocol owns output naming, task retries, append, truncate, and static or dynamic
partition overwrite.

### Partitioned Data

`partitionBy` writes each partition to a Hive-style `column=value` directory:

```java
df.write()
    .format("vortex")
    .partitionBy("year", "country")
    .mode(SaveMode.Overwrite)
    .save("/path/to/output");
```

When the connector reads a directory, it adds the `column=value` directory names to the schema
as partition columns.

### Bucketing and Write Options

Catalog tables can also be bucketed, with `bucketBy(...).saveAsTable(...)`, `CLUSTERED BY`, or
`PARTITIONED BY (bucket(n, col))`. Spark writes these as its standard bucket files, so joins and
aggregations on the bucket columns can skip the shuffle. Spark's session catalog rejects the
`years`, `months`, `days`, and `hours` transforms for every file format. To partition by time,
derive the column and partition by it, for example `withColumn("year", year(col("ts")))`.

| Option                     | Default | Description                                                              |
|----------------------------|---------|--------------------------------------------------------------------------|
| `batch.size`               | `2048`  | Rows buffered per write batch; range 1–65536.                            |
| `vortex.write.batch.size`  | —       | Rows buffered per write batch for Vortex alone, overriding `batch.size`. |
| `vortex.write.batch.bytes` | —       | Also flush a write batch once its Arrow buffers reach this many bytes.   |
| `vortex.write.compact`     | `false` | Write with the compact strategy: smaller files, slower reads.            |

The byte limit counts the capacity Arrow has allocated, including nested buffers. It is checked
after each complete row, so one large row can exceed it, and null values are only allocated when
the batch is written. It bounds the open batch, not the process: native code may still hold
earlier batches and compression buffers.

The writer keeps each column's buffer sizes from one batch to the next, so steady data does not
regrow them every batch. When a batch uses less than a quarter of a buffer of a string or binary
field, or of the buffers holding a list or map's elements, that field starts the next batch small
again, so one batch of outlier values does not inflate every later one. After a batch that reaches
`vortex.write.batch.bytes`, every column starts the next batch small.

## Spark SQL

Vortex works as a native file format on Spark 3.5 and 4.x:

```sql
CREATE TEMPORARY VIEW people
USING vortex
OPTIONS (path '/path/to/data');

CREATE TABLE student (id INT, name STRING, age INT)
USING vortex;

INSERT INTO student VALUES (1, 'Alice', 20), (2, 'Bob', 21);
SELECT * FROM student;
```

With a `LOCATION` clause, the table is external. Without one, Spark stores it below the warehouse
directory and deletes its files on `DROP TABLE`. `CREATE TABLE ... AS SELECT` is also supported.

Existing files can be queried directly without registering a catalog:

```sql
SELECT * FROM vortex.`/path/to/data`;
```

As with Spark's built-in file formats, direct path queries are read-only. To write to a path from
SQL, create a table over it with `LOCATION` and insert into the table.

## Choosing the V2 or V1 Code Path

By default Vortex reads and writes through Spark's DataSource V2 file API. Catalog tables use the V1
file format instead, and so does every path when `vortex` is listed in
`spark.sql.sources.useV1SourceList`:

```python
spark.conf.set("spark.sql.sources.useV1SourceList", "vortex")
```

Spark lists all of its own file formats there by default. Two features are only available on the V1
path:

- the `_metadata` column, which Spark's V2 file API does not expose;
- dynamic partition pruning, which Spark applies to V1 relations only.

Filter pushdown, column pruning, partition pruning, and partitioned writes work on both paths.
`COUNT(*)` footer pushdown, nested struct pruning, and footer-backed scan statistics are V2 only.

## I/O and Remote Storage

Spark lists files and discovers partitions through Hadoop, and all file content is read and
written through Hadoop streams, so the connector inherits Spark's filesystem implementations,
credentials, and retry behavior. Configure remote storage through Spark's Hadoop configuration
and use the matching Hadoop scheme, for example `s3a://` for S3 and `abfs://` for Azure. Vortex's
own storage clients are not used by the Spark connector.

| Option                          | Default    | Description |
|---------------------------------|------------|-------------|
| `vortex.readConcurrency`        | `0`        | Maximum Hadoop read upcalls per file; `0` uses the native default. |
| `vortex.read.coalesce.distance` | `1048576`  | Maximum gap in bytes between storage reads that the reader merges into one request; `0` merges only adjacent or overlapping reads. A larger gap makes fewer requests but reads more bytes. |
| `vortex.read.coalesce.maxSize`  | `16777216` | Maximum span in bytes of a merged read. Must be positive. |
| `vortex.splitConcurrency`       | `0`        | Most row splits of a file decoded at once by one task; `0` uses the native default of four per core. Lowering this reduces memory held by concurrent split decoding and Arrow conversion. A scan with both a filter and a limit may also retain one trimmed array per split while preparing output. This does not cap total native memory or I/O read-ahead. |
| `vortex.workerThreads`          | `4`        | Background threads driving Vortex futures. JVM-wide, and set once per JVM by the first read or write. |
| `vortex.session.provider`       | —          | Fully-qualified name of a `VortexSessionProvider` supplying a custom session on the driver and on every executor. |
| `vortex.aggregatePushdown`      | `true`     | Answer `COUNT(*)` from file footers. |
| `vortex.splitFiles`             | `true`     | Let Spark split a large file across tasks, as it does Parquet files. |
| `vortex.read.ordered`           | `false`    | Preserve the file's stored row order within each Spark file split. Use `ORDER BY` to order query results across splits and files. |
| `vortex.mergeSchema`            | `true`     | Merge every file's footer schema, rather than reading one footer. |
| `vortex.stats.rowCount`         | `true`     | Read footer row counts for Spark statistics. |
| `vortex.footerParallelism`      | `8`        | Maximum concurrent footer reads, for schema merging and statistics. |
| `vortex.stats.maxFiles`         | `1000`     | Skip footer row counts above this file count; `0` removes the bound. |

Option names are matched without regard to case, as they are everywhere else in Spark.

Scan statistics cost one read per file on the driver, before the job starts. `vortex.stats.maxFiles`
keeps planning bounded on a large dataset by reporting no row count instead. Raise it when exact
row counts matter more than planning time, or set `vortex.stats.rowCount` to `false` to stop
reading footers at all.

Each task of a split file reads the rows at the same fraction of the file as its byte range, cut
on 8192-row boundaries. A footer is read again on executors that haven't cached it, and a chunk
that spans a cut is decoded by both tasks next to it.

### Custom Session

All reads and writes in a JVM share one native Vortex session. To use a custom session, set
the `vortex.session.provider` option to the class name of a
`dev.vortex.spark.VortexSessionProvider` implementation with a no-argument constructor. Each
executor creates the session one time and uses it for the life of the JVM.

## Supported Types

| Spark Type         | Vortex Type                           |
|--------------------|---------------------------------------|
| `BooleanType`      | Bool                                  |
| `ByteType`         | Int8 / UInt8                          |
| `ShortType`        | Int16 / UInt16                        |
| `IntegerType`      | Int32 / UInt32                        |
| `LongType`         | Int64 / UInt64                        |
| `FloatType`        | Float32                               |
| `DoubleType`       | Float64                               |
| `StringType`       | Utf8                                  |
| `BinaryType`       | Binary                                |
| `DecimalType`      | Decimal                               |
| `DateType`         | Date (days)                           |
| `TimestampType`    | Timestamp (microseconds, UTC)         |
| `TimestampNTZType` | Timestamp (microseconds, no timezone) |
| `ArrayType`        | List                                  |
| `StructType`       | Struct                                |
| `MapType`          | Map                                   |
| `VariantType`      | Variant (Spark 4.x)                   |

The Spark 4 connectors read and write `VARIANT` columns (top-level and nested inside structs,
arrays, and maps) using Vortex's Parquet Variant extension (`arrow.parquet.variant`).
