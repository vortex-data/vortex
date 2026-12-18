# PolarSignals profiling benchmark

A synthetic continuous-profiling workload with ten nullable dictionary-string
labels. Fill rates range from 0% to 100%, with cardinalities from 4 to 800.
Consecutive samples repeat label sets, with lowercase values such as `comm_0`.
NULL labels do not match positive or negative string predicates.

Stacks are lists of location structs containing lists of line structs, with
dictionary-encoded scalar children. Profile metadata uses dictionary strings,
period and duration use Int64, and timestamps use nanoseconds in UTC.

The queries exercise:

- Narrow and wide time windows with profile metadata filters and stack projection.
- Raw equality and regular expressions on a label.
- Time-bucket sums, label grouping, distinct labels, mapping files and profile types.
- A positive conjunction of lowercase equality, substring, prefix, suffix and
  membership filters across labels, with stack projection.
- A negative conjunction of lowercase inequality, absent substring, prefix,
  suffix and nonmembership filters, with time-bucket sums.
- An equivalent positive ILIKE conjunction with the same stack projection.
  Escaped underscores match literal underscores rather than wildcard characters.

At scale factor 1, the generator writes one million rows in deterministic
10,000-row batches. Parquet uses Zstd level 3. Generic conversion writes standard
or compact Vortex files, whose physical encodings are selected by the writer.

Parquet-versus-Vortex timings include representation differences. String filters
can execute above the scan, so inspect physical plans separately from timings.
The string values are lowercase ASCII. Lowercase filters exercise function
evaluation but do not change these values or measure Unicode performance.

## CI variant

CI runs this suite from local NVMe as the `PolarSignals Profiling` PR comment.
It runs DataFusion over Vortex only, without a Parquet drift control.

Q13 projects all labels from `stacktraces_run_end`, an alias over the same files
requesting each label as `RunEndEncoded<Int32, Dictionary<UInt32, Utf8>>`.
It runs in the main suite and checks that all one million rows return at scale factor 1.
Q0–Q12 keep their existing schema and query IDs. Q13 shares their dataset identity
and can be selected or excluded with the normal query selector.
Its timing includes the scan and Arrow export, without grouping or filtering.
Physical encodings remain the writer's choice; this is not guaranteed coverage
of every sparse or masked encoding. The focused Arrow export microbenchmarks
cover those inputs separately.

## Running locally

```bash
vx-bench run polarsignals --engine datafusion --format vortex
```

For the REE label export case, use the file integration (the default):

```bash
vx-bench run polarsignals --engine datafusion --format vortex --queries 13
```

The Scan API infers its own Arrow schema and cannot exercise this target type.
Use `--exclude-queries 13` for Scan API or Parquet comparisons of Q0–Q12.
