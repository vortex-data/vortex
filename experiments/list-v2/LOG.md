<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# List layout on scan V2: experiment log

Branch `mk/list-v2-exp`. Newest entries at the bottom. This file is the durable record: if a
session dies, start here.

**Goal.** `vortex.list` scanned by V2 must match or beat `vortex.list` scanned by V1 on DataFusion
for StatPopGen and PolarSignals, on NVMe and S3. Build a broader list benchmark set alongside.

## Machine and commands

- `c8gd.8xlarge`, 32 vCPU arm64, 61 GiB, NVMe at `/data` (wiped if the instance stops).
- Env from `/etc/profile.d/vortex-bench.sh`: `CARGO_TARGET_DIR=/data/target`,
  `RUSTFLAGS="-C target-cpu=native -C force-frame-pointers=yes"`.
- Build: `cargo build -p datafusion-bench --profile release_debug` and
  `cargo build -p vortex-bench --bin data-gen --profile release_debug`.
  (The `unstable_encodings` feature named in the bench skill no longer exists.)
- Data: `data-gen polarsignals --formats parquet,vortex`,
  `data-gen statpopgen --formats parquet,vortex --opt scale-factor=100`. Data lands in
  `vortex-bench/data/`. Both suites write the list layout through the `bench` edition.
- Run: `datafusion-bench <suite> --formats vortex --scan-v1 <true|false> -i 5 [-q 9,10]
  [--opt scale-factor=100] [--show-metrics] [-d gh-json -o out.jsonl]`.
- Logs of long commands are kept in `/data/logs/` (not durable).

## State of the world at the start (2026-12-14, develop `7ac47fdb3`)

- V2 execution is now push-based pipelines (`Source`/`Operator`/ports, `Compiler::join`). See
  `docs/developer-guide/internals/scan-{planning,execution,operators}.md`.
- `List::new_plan` lowers to `ListPack` (slots `[elements, offsets, validity]`), but `ListPack` has
  no `compile`, so V2 fails with "Plan vortex.plan.list_pack has no pipeline implementation".
- `Cx::compile` (deferred compile, #11655) does not exist in the pipeline engine. Sources can
  request reads at any step, and `Core::add_pipeline` can add pipelines at any time, but a source
  has no way to ask for one.
- The orchestrator pins PolarSignals, StatPopGen and tpch-nested to V1
  (`BENCHMARKS_WITHOUT_SCAN_V2`).
- The V1 `ListReader` reads offsets, then the bounding element range: two dependent rounds per
  nesting level. `is_null` reads validity only; `list_length` reads offsets and validity.
- The writer (`ListLayoutStrategy`) writes one global `u64` offsets stream and one elements stream
  for the whole column; element chunks are not aligned to rows.

## Prior work

All of it predates the pipeline engine (603+ commits behind develop).

| Design | Where | Rounds per list level | Elements read | Format change |
|---|---|---|---|---|
| Element index in layout metadata (list holding every 8,192nd element row) | #11228, #11229, #11275 (`mk/list-element-samples` … `mk/scan-v2-list-pack`); port #11652 | 1 | up to a stride extra each side; null spans read; no index → whole column | two metadata fields |
| Offsets first, then compile elements at run time | #11655, #11656 (gatesn); #12435 (robert3005, `rk/scan-v2-list-layout`) | 2 | exact | none |
| Index as a segment (auxiliary child) | discussed only | 2 for the first touch | bounded | new child |

Supporting PRs in the old stack: #12076 (`is_null`/`list_length` read only validity/offsets),
#11276 (wide-projection planning), #11277 (unfiltered LIMIT caps rows), #11278 (chunks of about
half a million elements on a 1,024-row grid; DataFusion partitions cut on the same grid),
#11272 (mask element reads to selected lists), #11279 (bench on V2).

Numbers reported then (ratio to develop V1, lower is better):

| Suite | #12435 | old stack |
|---|---|---|
| StatPopGen NVMe, DataFusion (96-core CI) | 1.07 | 1.18 (before the partition fix) |
| StatPopGen S3, DataFusion | 1.00 | 0.88 |
| PolarSignals, DataFusion | 0.82 | 0.97 |
| StatPopGen NVMe, DataFusion, local 4-core | — | 0.95 |

Known causes of V2 > V1:

- DataFusion byte partitions snapped to 8,192-row blocks: 13 of 96 partitions got rows on the
  100,000-row StatPopGen file (V1 fills 64). q09 2.07×, q10 1.79×. Fixed by `f40c14e0f`, checked
  only on 4 cores.
- StatPopGen q02–q06 regressed 5–24% in both designs. Unexplained.
- PolarSignals q01/q03/q08 5–17% behind. Unexplained.

Decisions and opinions recorded from the owner (mhk197):

- Does not want the index in the footer. Asked of an index segment: "why not just read the
  offsets?"
- Prefers handing the engine a large batch that is cut into smaller tasks.
- Dec 2 direction (fragments only): an exact boundary index as the baseline, offsets-first as a
  per-morsel refinement, units cut by leaf-element work, prepare once per file.
- Rejected by measurement: reading all offsets up front per file (294 MB in memory on StatPopGen,
  selective queries 2.3–2.4× slower); non-delta offsets (+8% PolarSignals, +16% StatPopGen file
  size).

**Lost:** the Dec 3–5 EC2 session on branch `mk/list-index` ("ablation sweep", "inline-pieces
case") was never pushed, its box is deleted, and its transcript is only readable from the owner's
trusted devices.

## How other formats do it

| System | Structure storage | How rows map to elements | Dependent rounds for data |
|---|---|---|---|
| Parquet | rep/def levels in the same page as values | OffsetIndex `first_row_index` per page; pages start on row boundaries | 1 (levels co-located), pays per-element level decode |
| ORC | LENGTH stream + child column | row index every 10,000 rows holds positions for every stream, child included | 1 once indexes are loaded |
| ClickHouse | `size0` stream + elements stream | a mark per 8,192-row granule for each substream | 1 |
| Lance 2.1 mini-block | rep/def per ~4–8 KiB chunk, chunks cut by value count | repetition index: rows starting per chunk + trailing partial items; cached | 1 |
| Lance 2.1 full-zip | control word per value | one offset per row, not cached | 2 |
| Lance 2.0 | Arrow-style offsets per layer | read offsets first | one per layer (the problem here) |
| DuckDB native | cumulative end offsets + child | reads the offset, then seeks the child; prefetch guesses the child range from the average list length | 2, softened by the speculative prefetch |
| Arrow IPC | offsets + child per record batch | whole batch | 1, batch granularity |

Takeaways:

1. Every format that reads lists in one round keeps a coarse row→element map (one entry per
   granule, page or chunk), loaded once and cached. None keeps it per row.
2. Row-aligned element chunks make that map implicit (Parquet pages, ClickHouse granules).
3. DuckDB shows the map can be a *guess*: prefetch from the average length and stay exact by
   reading the offsets anyway.
4. Lengths in chunks plus cumulative counts at chunk boundaries is the common hybrid.

## Candidate designs for the pipeline engine

- **A. Offsets-first, exact.** `ListPack` source takes offsets (and validity), then asks the scan
  to compile the element child over exactly the selected element ranges. Needs a way for a source
  to add pipelines at run time. No format change. Two rounds per level, as V1.
- **B. A + speculative element prefetch.** While offsets are in flight, publish `Prefetch` hints
  for the element segments a prediction covers. Prediction sources, cheapest first: average list
  length (`elements.row_count / row_count`), which is exact for StatPopGen; min/max of offsets
  zones if the offsets child is zoned (monotonic offsets make zone min/max an exact element
  range per zone). Correctness never depends on the guess.
- **C. Row-aligned element chunks in the writer.** The layout tree itself becomes the map.
- **D. Stored index** (metadata or child), as in the old stack.

**Owner's direction (2026-12-14):** recursive shredding plus an element index (D) is the expected
answer. Research and baselines continue first; A stays relevant as the fallback for files without
an index and as the exact refinement, and B as a no-format-change comparison point.

## Design notes after the research (2026-12-14)

- Recursive shredding already exists in the writer: the elements child goes back through the
  table dispatcher, so `list<struct>` becomes a struct layout of per-field columns and
  `list<list>` a nested list layout. Each list level is wrapped in `Zoned` and repartitioned in
  its own row space.
- With an index, `ListPack::compile` stays static and fits the pipeline engine as it is: bound
  the element range of `(rows, mask)` from the index, compile offsets over `rows` (+1), validity
  over `rows`, elements over the bound, and join them behind a `ListSource` that trims to the
  exact offsets when they arrive. Nested levels bound through their own index, so depth adds no
  round.
- Index precision mostly buys IO, and IO granularity is the element segment. Decode of the
  over-read can stay lazy if `ListSource` slices before anything canonicalizes. So a coarse index
  may be enough; that is an experiment, not a given.
- Stride choice: the old index sampled every 8,192nd *element*, so long lists made it large
  (StatPopGen: 3.3 MB uncapped, footers +27–39%). A *row* stride (ClickHouse marks: the element
  offset at every K-th row, i.e. `offsets[::K]`) is 98 entries per column at K=1,024 on StatPopGen
  and 977 on PolarSignals, and is exact for scans cut on the same row grid. Its weakness is point
  reads of long lists (one stride is 4.25M elements on StatPopGen `GT`).
- Placement, given the owner's footer objection: an auxiliary child segment written at the file
  tail is picked up by the footer's initial read (`collect_initial_segments` in
  `vortex-file/src/open.rs`) at no extra round, without growing the footer flatbuffer, and falls
  back to one read per file, kept in the `ValueCache`. That needs a "load once per file before
  chunking" step, like the zone tables in `PrunePlanner`. Metadata placement is the simpler
  first prototype; the engine side is the same.

## Experiments

### E0. V1 baseline on develop, NVMe (2026-12-14)

`datafusion-bench <suite> --formats vortex --scan-v1 true -i 5`, commit `0220b015a` (develop
`7ac47fdb3` plus this log), 32 partitions. Medians in ms. Raw: `results/base-v1-*.jsonl`.

| PolarSignals (1M rows, 659 MB) | ms | StatPopGen SF100 (100k rows, 1.63 GB) | ms |
|---|---|---|---|
| q00 | 28.7 | q00 | 1.7 |
| q01 | 68.7 | q01 | 3.8 |
| q02 | 8.8 | q02 | 40.1 |
| q03 | 69.0 | q03 | 90.7 |
| q04 | 6.2 | q04 | 87.4 |
| q05 | 7.2 | q05 | 40.5 |
| q06 | 17.9 | q06 | 141.6 |
| q07 | 5.7 | q07 | 195.7 |
| q08 | 124.6 | q08 | 202.2 |
| q09 | 4.7 | q09 | 111.7 |
| q10 | 10.7 | q10 | 263.8 |
| q11 | 10.7 | | |
| q12 | 11.6 | | |

V2 on the same files fails: "Plan vortex.plan.list_pack has no pipeline implementation".
Compare runs with `experiments/list-v2/cmp.py base.jsonl cand.jsonl`.

## Benchmark setup (owner: "benchmarks should guide design, so come up with those first")

Three layers, all run by `experiments/list-v2/bench.sh <label> <suite> <nvme|s3> <v1|v2>` and
compared with `experiments/list-v2/cmp.py base.jsonl cand.jsonl`.

1. **Acceptance**: `statpopgen` (SF 100) and `polarsignals` (SF 1), DataFusion, V2 against V1.
2. **Synthetic**: the new `listbench` suite (`vortex-bench/src/listbench`,
   `vortex-bench/sql/listbench.md`). Eight tables, each one shape of list data (short, fixed
   long, vectors, heavy-tailed, nested structs, strings, mostly null, three levels deep), and
   one set of query shapes over all of them (full, 1% range, point, scattered 0.1%/1%/10%,
   lengths only, validity only, limit, length filter, element aggregates, unnest). Row counts
   scale with `--opt scale-factor`; `--opt tables=a,b` restricts it.
3. **Real data**: `tpch-nested` and `gharchive` already in the repo; Overture and an embeddings
   set are still to add.

**S3** is the latency simulator from `origin/ji/s3-simulated-benchmarks` (files copied onto this
branch unchanged: `vortex-bench/src/s3`, `s3-simulate`, `benchmarks/s3/run.py`). It serves the
data from RAM over loopback HTTP and delays each request by a draw from
`benchmarks/s3/profiles/ci-us-east-1-c8gd16.json`, learned from CI's real S3 traces (hot GET p50
about 27 ms up to 256 KiB, 32 ms at 1 MiB, 91 ms at 8 MiB; p99 62 to 357 ms). The manifest it
writes has the GET count, bytes read and peak in-flight requests for the whole command.
PolarSignals gained `remote-data-dir` support so it can run against it.

## E1: three-way baseline (owner: focus on DataFusion, V1 list vs V2 flat vs V2 list)

`DATA=flat` copies are the same Parquet converted with `VORTEX_BENCH_LIST_LAYOUT=0` into
`/data/bench-flat` (`VORTEX_BENCH_DATA_DIR`). V2 with the list layout fails today ("no pipeline
implementation"), so the third column is still missing. Raw results: `results/e1-*`.
Ratios are to V1 with the list layout; above 1 is slower.

| Suite, storage              | V1 flat | V2 flat | GETs: V1 list / V1 flat / V2 flat |
| --------------------------- | ------- | ------- | --------------------------------- |
| PolarSignals SF 1, NVMe     | 0.98x   | 1.01x   |                                   |
| StatPopGen SF 100, NVMe     | 1.48x   | 1.87x   |                                   |
| listbench SF 10, NVMe (115) | 1.24x   | 1.19x   |                                   |
| PolarSignals SF 1, sim S3   | 0.94x   | 0.91x   | 2075 / 420 / 394                  |
| StatPopGen SF 100, sim S3   | 1.08x   | 1.16x   | 2867 / 426 / 467                  |

(S3 runs are 3 iterations with sampled latency, so single queries are noisy.)

Findings:

- **V1's list layout makes 5 to 7 times as many requests on S3** for the same bytes. It still
  wins StatPopGen q03-q06, q09, q10 (1.2-1.6x) but loses PolarSignals q02, q10, q11 (0.4-0.6x
  for V2 flat). Request count is the thing to fix, which is what an element index is for.
- **StatPopGen on NVMe needs the list layout**: every query that reads elements is 1.4-2.0x
  slower without it, on V1 and V2 alike.
- **PolarSignals on NVMe**: V2 flat is 20-25% faster on the nine queries that project no list
  and 1.5-3.3x slower on the four that do (q00, q01, q03, q08).
- **listbench, NVMe** (`lb.py` prints the table-by-shape grid):
  - Scattered rows (shapes 3, 4, 5, 7) of short lists: V2 flat is 0.44-0.68x. V1's list layout
    reads 0.1% of rows for about 70% of a full scan's cost. So V1 list is not the bar here; the
    bar is the better of V1 list and V2 flat per shape.
  - Full scans of wide or long elements favour the list layout: structs 1.38x, events 1.35x,
    vectors 1.84x for V2 flat.
  - A contiguous 1% of nested data is V2 flat's worst case: structs 6.2x, events 2.2x, deep 1.8x.
  - `LIMIT 10`: V2 flat is 2-67x slower (it reads a whole chunk; V1 takes about 1 ms).
  - `array_length(v) > 50`: 10x (vectors) and 8.7x (structs) slower on V2 flat: lengths need
    elements there.
  - `SUM(array_length(v))` costs V1 list the same as a full scan, so lengths-only is not
    pushed down for that shape even on V1.
  - StatPopGen q01 (`array_length ... LIMIT 1`) is 7.8x slower on V2 flat on NVMe.
- PolarSignals q03 against Lance (0.53x of V1 list on NVMe): q03 costs Vortex what q01 does,
  and Lance what q02 does, so the regex on `labels.comm` is most likely evaluated above the
  Vortex scan. Not confirmed with a plan yet.

Cross-engine runs (`engines.sh`; DataFusion+Parquet/Lance, DuckDB+Parquet/native) are parked at
the owner's request; partial results are in `/data/results/e0-*`. NVMe geomeans against V1 list:
PolarSignals Parquet 5.31x, Lance 3.22x; StatPopGen Parquet 2.04x, DuckDB+Parquet 11.9x,
DuckDB native 21.5x. PolarSignals SQL uses `arrow_cast`, so it does not run on DuckDB;
`lance-bench` lacks `list_sum` and lambdas. Needs `PROTOC=/data/tools/protoc/bin/protoc`,
`BINDGEN_EXTRA_CLANG_ARGS=-I/usr/lib/gcc/aarch64-linux-gnu/15/include` to build and
`/data/tools/duckdb` on `PATH` to generate DuckDB data.

## E2: offsets-first `ListPack` on the pipeline engine

First V2 scan of the list layout on current `develop`. `ListPack::compile` joins the offsets
(rows `r..r+n+1`, trimmed to the selected span) and the validity behind a `ListSource`
(`vortex-scan/src/plan/builtins/list_pack/execute.rs`). Once the offsets close, the source builds
a nested `pipeline::Scan` of the elements plan over exactly the element rows the selected lists
hold, with the exact element mask, and forwards that scan's reads as its own
(`Turn::Read` -> `cx.request_read`, `cx.take_segment` -> `scan.deliver`). No engine change, no
format change, and nesting recurses for free: an inner `ListPack` runs the same way inside the
nested scan. Cost: one dependent read round per nesting level, and no element segment is known
at compile time (so nothing is announced or prefetched for elements).

All three suites run. NVMe, ratio to V1 list (geomean): PolarSignals 1.02x (V2 flat 1.01x),
StatPopGen 1.92x (V2 flat 1.87x), listbench SF 10 1.20x (V2 flat 1.19x). So V2 list is about
V2 flat: the list code is not what separates V2 from V1 here.

## E3: chunk size (StatPopGen, NVMe, V2 list)

A non-identity projection runs in `MAX_ROWS_PER_CHUNK` = 65,536-row chunks whatever the rows
weigh. StatPopGen has 100,000 rows of about 3,000-element lists: two chunks on 32 cores.
`VORTEX_SCAN_CHUNK_ROWS` (experiment knob in `prepare.rs`) overrides it:

| chunk rows | 65,536 (default) | 8,192 | 2,048 | 512   | 128   |
| ---------- | ---------------- | ----- | ----- | ----- | ----- |
| geomean    | 1.92x            | 1.94x | 1.34x | 1.20x | 1.21x |

At 512 rows q02-q08 are within 5% of V1 list either way. What is left: q01
(`array_length ... LIMIT 1`, 2.7x: needs lengths from offsets alone, and limit), q09 (1.5x) and
q10 (1.8x). 8,192 behaving like 65,536 is unexplained.

Conclusion: chunks must be sized by what the projection reads, and a list's elements per row
(`elements.row_count / row_count`, free from the layout) is the missing input.

Next: (a) `list_length` / `is_null` pushdown through `ListPack`; (b) chunk sizing from the plan;
(c) request rounds on simulated S3 and the element index; (d) PolarSignals q00 (3.3x on V2,
flat and list alike) and StatPopGen q09/q10; (e) `LIMIT`.

## E2/E3 on simulated S3 (V2 list, offsets first)

| Suite        | V2 flat | V2 list | V2 list, 512-row chunks | GETs: V1 list / V2 flat / V2 list / 512 |
| ------------ | ------- | ------- | ----------------------- | --------------------------------------- |
| PolarSignals | 0.91x   | 0.87x   |                         | 2075 / 394 / 2503 / -                   |
| StatPopGen   | 1.16x   | 1.34x   | 1.18x                   | 2867 / 467 / 817 / 2283                 |

V2 list already beats V1 list on PolarSignals on S3. The list layout costs 5-6x the requests of
the flat layout on both engines: element reads come one chunk at a time after the offsets, so
the IO layer cannot coalesce them. That is the case for knowing the element range up front.

## E4: lengths and validity without elements

`ExpressionListPackRule` (`list_pack/lengths.rs`): an `Eval` over a `ListPack` whose expression
reads only `is_null`/`is_not_null` of the list becomes an `Eval` over the validity child; one that
reads `list_length` becomes an `Eval` over a new `ListLengths` plan (offsets + validity).
listbench SF 10 NVMe geomean 1.20x -> 1.07x of V1 list. `array_length(v) > 50` went from up to
14x to 0.4-1.3x; `v IS NULL` on `sparse` from 7.4x to 0.9x. `SUM(array_length(v))` is unchanged
on both engines: DataFusion evaluates that projection above the scan, so the scan is asked for
`v` whole.

## E5: LIMIT

The V2 DataFusion opener passed no limit to the scan and trimmed its output with a
`LimitStream`, so `LIMIT 10` read whole chunks. With no filter, the limit is now the first rows
of the partition's row range (`persistent/opener.rs`). `LIMIT 10` on listbench: 3-72x -> 0.7-1.9x
(1-2 ms either way). StatPopGen q01: 14.4x -> 1.03x.

## E6: projection morsel rows (`VORTEX_SCAN_OUTPUT_ROWS`, default 65,536)

Not the cause of the nested range gap: structs shape 1 is 6.8x at the default, 7.6x at 4,096 and
11.9x at 512. PolarSignals q08 improves at 4,096 (1.49x -> 1.04x), q00 does not (3.3x).

## E7/E8: where the nested range and PolarSignals gaps come from

`perf` on listbench q401 (`structs`, contiguous 1%): V1 burns *more* CPU than V2 (11.4B vs 7.6B
cycles over 30 runs) and still finishes 7x sooner. V2 runs the selected rows on one task. The
unit of parallel work in V2 is the chunk (`ChunkPlanner` spawns one planner per chunk; anything a
chunk spawns itself runs inline on that chunk's run), and a filtered scan uses 131,072-row
chunks, so 100,000 selected rows of 30-element struct lists are one or two tasks.

- E7, spawning each projection piece as its own planner (`VORTEX_SCAN_SPAWN_PIECES`): no help,
  because nested spawns run inline. Left in as a knob, off by default.
- E8, `VORTEX_SCAN_CHUNK_ROWS` sweep (NVMe, ratio to V1 list):

| chunk rows           | default | 16,384 | 4,096 | 1,024 |
| -------------------- | ------- | ------ | ----- | ----- |
| PolarSignals geomean | 1.02x   | 0.92x  | 0.83x | 0.98x |
| PolarSignals q00     | 3.33x   | 1.83x  | 0.64x | 0.65x |
| structs, 1% range    | 6.8x    | 1.73x  | 0.98x | 1.00x |
| events, 1% range     | 2.5x    | 1.49x  | 0.80x | 0.65x |
| vectors, 1% range    | 1.02x   | 0.89x  | 0.72x | 0.45x |
| short, full scan     | 0.97x   | 1.08x  | 1.39x | 3.08x |

The best chunk size differs by two orders of magnitude between tables, but it is about one
million leaf values per chunk in all of them (StatPopGen from E3 included: 3,000 values a row,
best at 512 rows).

## E9: chunks sized by values, not rows

`plan::values_per_row` (`vortex-scan/src/plan/weight.rs`) estimates the leaf values a plan reads
per row from its shape alone: a struct is the sum of its fields, a list is one offset plus
`elements.row_count / row_count` times its elements, recursively. `prepare` caps the chunk at
`CHUNK_VALUES` = 1,048,576 values (floor 64 rows; `VORTEX_SCAN_CHUNK_VALUES` overrides). Scans
of flat columns keep their sizes. It needs the list layout: a list stored in a flat layout shows
the planner nothing about its length.

NVMe, DataFusion, ratio to V1 list (geomean), with E2+E4+E5+E9:

| Suite             | V2 flat (develop) | V2 list (this branch) |
| ----------------- | ----------------- | --------------------- |
| PolarSignals SF 1 | 1.01x             | **0.80x**             |
| StatPopGen SF 100 | 1.87x             | **1.14x**             |
| listbench SF 10   | 1.19x             | **0.82x**             |

StatPopGen is within 9% of V1 on every query but q09 (1.56x) and q10 (1.84x). listbench's worst
cells are now `structs` and `events` scattered reads and length scans at 1.1-1.2x, and
`LIMIT 10` on `structs` at 1.5x (2.5 ms vs 3.7 ms).
