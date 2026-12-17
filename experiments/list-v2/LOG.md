<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# List layout on scan V2: experiment log

Branch `mk/list-v2-exp`. Newest entries at the bottom. This file is the durable record: if a
session dies, start here.

**Goal.** `vortex.list` scanned by V2 must match or beat `vortex.list` scanned by V1 on DataFusion
for StatPopGen and PolarSignals, on NVMe and S3. Build a broader list benchmark set alongside.

## Where it stands (2026-12-16, after E46)

`DESIGN.md` beside this file is the design in full. Ratio to V1 with the list layout,
DataFusion, geomean of the minimum (E43 without narrowing, which is the tree since E44; nested
TPC-H E46). S3 is the simulator with shared bandwidth (E37).

| Suite | NVMe | Simulated S3 |
| ----- | ---- | ------------ |
| PolarSignals SF 1 | 0.81 | 0.80 |
| StatPopGen SF 100 | 1.01 | 0.75 |
| Nested TPC-H SF 10 (not tuned on) | 0.92 | 0.96 (0.99 by median) |
| listbench SF 10: everything | 0.95 | 0.88 |
| 1% range | 0.64 | 0.62 |
| one row | 0.76 | 0.70 |
| 0.1% scattered | 0.66 | 0.69 |
| 10% scattered | 0.84 | 0.88 |
| `LIMIT 10` (E48) | 0.98 | 0.57 |
| GitHub Archive, one day, 10 list queries (E47, E48) | 0.70 | 0.90 |

The design, each piece with the experiment that shows what it buys:

1. **Lists are shredded recursively** (`[elements, offsets, validity?]`, global offsets); that
   is the writer's and was already so.
2. **An element index in the list layout's metadata**, laid on the grid the writer cuts
   chunks on: at every 1 MiB of the heaviest column beneath the list (through nested lists),
   the list that starts there and the one before it. About 7 bytes per uncompressed MiB, no
   cap (E39, E42, E43). It lets a scan ask for exactly the element chunks its lists are in,
   in the same round as the offsets, at every nesting level. It changes when bytes are asked
   for and nothing else; a list without one reads offsets first. Worth 0.75 against 0.93 on
   StatPopGen on S3 and every shape of listbench there; nothing on NVMe. There is no estimate
   in the reader any more (E44).
3. **Scans that read lists size their chunks by values** (2M a chunk, 512 rows or more), run
   as many chunks in a slot as make up 16M values (E38b), and cut what zone pruning kept for
   the cores it left idle (E41). Every other scan gets upstream's chunks.
4. **Small pieces**: lengths and validity answered from offsets alone, an unfiltered `LIMIT`
   read once from the first rows of each file (E48), byte partitions of small files cut on a
   finer grid.

Checks: `cargo test -p vortex-scan --lib` 554 passed and `cargo test -p vortex-layout --lib
layouts::list` 94 passed; V1 and V2 return the same rows on all 161 queries of the three
suites (E44). clippy and fmt have not been run.

Against #12435 (E39, E42, E45): level on NVMe, and 0.75 against 0.96 on StatPopGen on S3,
where it pays a round per list level. Its lead on StatPopGen q07 and q08 on NVMe is two
planning fixes for wide projections that are not list code (E45).

What is left behind V1, and whose it is:

- PolarSignals q05 on S3 (1.4; reads no list): a predicate read that costs a round. Measured
  fix in `02f9c19dc`, removed because it breaks an engine invariant.
- StatPopGen q03-q05 on NVMe: 6-11% behind at the best run, level at the median (E32).
- `LIMIT 10` on NVMe: 0.98 over eleven tables, 1.15-1.29 on four of them, on queries of
  1-3 ms: V2 builds the plan for the whole file.
- On GitHub Archive's short sparse lists of string structs, flat row chunks read as fast as
  the list layout or faster under either scan (E47). The writer's choice, not the scan's.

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

### E9 on simulated S3: small chunks cost rounds

Same code, simulated S3, ratio to V1 list (3 iterations):

| Suite             | V2 flat | V2 list, E2 (65,536-row chunks) | V2 list, E9 (1M-value chunks) |
| ----------------- | ------- | ------------------------------- | ----------------------------- |
| PolarSignals SF 1 | 0.91x   | 0.87x (2,503 GETs)              | 0.89x (7,038 GETs)            |
| StatPopGen SF 100 | 1.16x   | 1.34x (817 GETs)                | 1.37x (7,733 GETs)            |

V1 list makes 2,075 and 2,867 GETs for the same runs. So E9 fixed NVMe and left S3 where it
was, with three to nine times the requests.

## E10: what a list scan costs on S3, and reading elements ahead

**The latency model.** `ci-us-east-1-c8gd16.json` has a p50 of 27 ms for any GET up to 256 KiB,
29 ms up to 1 MiB and 88 ms up to 8 MiB, with p90 about 1.5x and p99 about 2.7x the p50. A GET
costs a round trip whatever it holds, so a scan's time is rounds times about 30 ms, plus the
tail of the slowest request of each round.

**A request trace.** `S3_SIMULATE_TRACE=<file>` (added to the simulator's server) writes one
line per GET; `experiments/list-v2/trace.py` groups them into rounds. StatPopGen q10, one run:

| Scan                                  | GETs | Rounds | IO wall time | Query time |
| ------------------------------------- | ---- | ------ | ------------ | ---------- |
| V1 list                               | 16   | 2      | 118 ms       | 346 ms     |
| V2 list, 1M-value chunks (E9)         | 273  | 15     | 562 ms       | 722 ms     |
| V2 list, 1M chunks, read-ahead        | 142+ | 14+    | 461 ms+      |            |
| V2 list, 4M chunks, read-ahead        | 14   | 1      | 94 ms        | 477 ms     |
| V2 list, 1M chunks, budget 1024, r-a  | 14   | 1      | 94 ms        | 480 ms     |

Two separate costs:

1. **Offsets, then elements, is two rounds.** V1 pays it too (2 rounds). Reading ahead removes
   it: `ListPack::compile` guesses the element rows of its lists from the average list
   (`rows * elements.row_count / row_count`, widened by a slack fraction), `ListSource` asks for
   the segments that guess compiles to together with the offsets, and the element scan takes
   what arrived and asks for whatever the guess missed. No format change: the guess is what an
   element index would say exactly. `VORTEX_LIST_GUESS=<slack>` enables it (off by default while
   it is an experiment); it is skipped when under half of the chunk's rows are selected.
2. **The chunk budget.** DataFusion's source runs `4 * cores` = 128 chunks at once
   (`ChunkBudget`). StatPopGen at 1M values per chunk is about 780 chunks of 128 rows, so they
   pass through the budget in about six waves of two rounds each. A chunk waiting for a read
   holds a slot it does not compute in. With the budget raised to 1,024
   (`VORTEX_SCAN_CHUNK_BUDGET`, experiment knob) or the chunks four times larger, every chunk's
   reads are in flight at once, the IO layer coalesces them into 14 GETs, and the scan takes one
   round. The coalescing works; the budget was the limit.

What is left of q10 after that is compute, not IO: 94 ms of IO in a 480 ms query, against V1's
118 ms in 346 ms. It is the same gap q10 shows on NVMe (1.84x).

Simulated S3, ratio to V1 list (3 iterations; the simulator's draws make single queries move by
10-20% between runs):

| V2 list configuration                  | PolarSignals | GETs  | StatPopGen | GETs  |
| -------------------------------------- | ------------ | ----- | ---------- | ----- |
| 1M values (E9)                         | 0.89x        | 7,038 | 1.37x      | 7,733 |
| 1M values, read-ahead, slack 0         | 0.85x        | 5,731 | 1.32x      | 7,090 |
| 1M values, read-ahead, slack 0.1       | 0.85x        | 5,756 | 1.15x      | 7,196 |
| 4M values                              | 0.83x        | 3,994 | 1.01x      | 710   |
| 4M values, read-ahead, slack 0.1       | **0.82x**    | 2,310 | **0.85x**  | 554   |
| 16M values, read-ahead, slack 0.1      | 0.86x        | 1,500 | 0.96x      | 554   |

At 4M values with read-ahead StatPopGen is under V1 on every query but q09 (1.04x) and q10
(1.43x), both compute. PolarSignals has q00 (1.27x), q01 (1.22x) and q05 (1.35x) over.

## E11: one chunk size for both storages

Read-ahead on (slack 0.1), chunk size swept. Ratio to V1 list, geomean.

NVMe (5 iterations; listbench 3):

| Chunk values | PolarSignals | StatPopGen | listbench SF 10 |
| ------------ | ------------ | ---------- | --------------- |
| 1M (E9)      | 0.78x        | 1.12x      | 0.82x           |
| 2M           | 0.80x        | 1.10x      | 0.82x           |
| 4M           | 0.83x        | 1.11x      | 0.82x           |

Read-ahead costs nothing on NVMe (E9 without it: 0.80x, 1.14x, 0.82x). NVMe is flat from 1M to
4M except PolarSignals q00, a narrow time range whose rows fit one or two 4M chunks (17.7 ms at
1M, 30.9 ms at 4M, V1 29.2 ms).

Simulated S3 (7 iterations, against a V1 baseline also run 7 times, `e11-*-s3-v1-list`; that
baseline is 1.00x and 1.02x of the 3-iteration one in geomean, with single queries off by up to
1.5x, so per-query S3 numbers below about 20% are noise):

| Chunk values | PolarSignals | GETs  | StatPopGen | GETs  |
| ------------ | ------------ | ----- | ---------- | ----- |
| 2M           | 0.80x        | 5,184 | 1.00x      | 4,669 |
| 4M           | 0.82x        | 4,686 | 0.85x      | 1,290 |

StatPopGen at 2M is 390 chunks, three waves through the budget of 128; at 4M it is 195, and
most of them are in flight together. So the chunk size only moves the point at which the budget
binds: a file four times larger would be back to waves at 4M. A scan on object storage wants its
reads in flight ahead of the chunks that compute on them, which the per-chunk budget does not
allow. That is an engine question, not a list one, and is left open here.

## E12: the coalescing cap

With read-ahead registered at compile time (`Scan::segments` of the guessed element rows, so a
nested list's guess is part of its parent's and a filter's prefetch sees it), PolarSignals q01
reads its lists in **one** round after the filter, 45 GETs for 334 MB, with no element segment
missed by the guess over 248 lists and 87% of the segments read ahead used
(`VORTEX_LIST_GUESS_STATS`). V1 takes 3 rounds and 178 GETs for the same bytes.

But the one round is slow. Every segment is asked for at once, so the IO layer coalesces
neighbours up to `CoalesceConfig::object_storage()`'s 16 MiB, and a 16 MiB GET takes about
300 ms in the model (27 ms to the first byte, then the connection's throughput). V1 asks in
three rounds, so its requests coalesce less and each finishes in 40-150 ms. Capping the
coalesced read (`VORTEX_COALESCE_MAX`, experiment knob in `FileSegmentSource`), q01, one run:

| Cap     | GETs in the data round | Slowest GET | Query time (two runs) |
| ------- | ---------------------- | ----------- | --------------------- |
| 16 MiB  | 45                     | 269-318 ms  | 482, 420 ms           |
| 8 MiB   | 64-70                  | 155-197 ms  | 420, 259 ms           |
| 4 MiB   | 113-116                | 106-107 ms  | 336, 222 ms           |
| 2 MiB   | 240 (192 + 48)         | 88 ms       | 340, 216 ms           |
| 1 MiB   | 425 (three waves)      | 77-644 ms   | 604, 732 ms           |
| V1, 16  | 178                    | 154 ms      | 409, 500 ms           |
| V1, 2   | 291                    | 147 ms      | 342, 315 ms           |

4 MiB is what `CoalesceConfig::file()` already uses. Below 2 MiB the requests pass the reader's
192 concurrent requests and queue.

Both acceptance suites on simulated S3, 4M-value chunks, read-ahead with slack 0.1, 7
iterations, ratio to V1 list at the default cap (`e11-*-s3-v1-list`):

| Scan, coalescing cap       | PolarSignals | GETs  | StatPopGen | GETs  |
| -------------------------- | ------------ | ----- | ---------- | ----- |
| V1 list, 16 MiB (baseline) | 1.00x        |       | 1.00x      |       |
| V1 list, 4 MiB             | 0.95x        | 5,564 | 0.94x      | 7,256 |
| V2 list, 16 MiB            | 0.83x        | 1,738 | 0.89x      | 1,223 |
| V2 list, 4 MiB             | **0.70x**    | 3,376 | **0.81x**  | 2,092 |
| V2 list, 2 MiB             | 0.68x        | 6,174 | 0.73x      | 3,129 |

V2 with the list layout is ahead of V1 with it on S3 at the default cap, and further ahead
with a smaller one, which helps V1 by 5% and V2 by 10-15%. The cap is a property of the IO
layer for every scan of object storage, so changing its default is the owner's call; nothing on
this branch changes it.

Still over V1 on S3: StatPopGen q10 (1.31x, compute, see NVMe) and PolarSignals q05 (1.4-1.5x,
64 ms against 95 ms; it reads no list and V2 on the flat layout is as slow, so it is V2's, not
the list's).

## Correctness: V2 list against V1 list

`VORTEX_BENCH_CHECKSUM=1` makes `datafusion-bench` print each query's row count and a hash of
its rows that does not depend on their order (experiment knob). V1 against V2 with read-ahead,
NVMe: PolarSignals 13 of 13 queries equal, StatPopGen 11 of 11, listbench SF 1 105 of 115. The
ten that differ are the nine `LIMIT 10` shapes, which have no `ORDER BY`, and `events` shape 43,
a `SUM` of doubles whose last bits follow the order of the batches; all ten have equal row
counts.

`vortex-scan/src/plan/builtins/list_pack/tests.rs` (117 cases, adapted from the parked port):
selections, nulls, empty lists, every offset type, nested lists, a list beside a column
chunked elsewhere, reads completing in either order, and decreasing offsets failing the scan.
They pass with read-ahead off, at slack 0.1 and at slack 1.0.

## E13: StatPopGen q09 and q10 were a partitioning problem

Both spend their time in DataFusion above the scan: q09's `SUM(LIST_SUM(GT))` runs in the
partial aggregate, q10's `array_sum(CAST(GT AS List(Float64)))` is a residual the opener
evaluates on each partition's stream. `perf` gave V2 less total CPU than V1 for q10 and 1.8x
the wall time; sampled by 20 ms, V1 keeps 32 cores busy and V2 keeps 32 busy for 50 ms (the
scan) and then exactly 12.

DataFusion cuts the 1.6 GB file into 32 byte ranges. V1 maps them to rows by the layout's
natural splits. V2's `partition_row_range` maps them in proportion and rounds to the executor's
8,192-row blocks, and StatPopGen has 100,000 rows: 12 blocks, so 20 of the 32 partitions are
empty. A file of few rows that is still large enough to split is a file of heavy rows, which is
what a list column makes.

Fix (`vortex-layout/src/scan/v2/mod.rs`): the partition grid is 8,192 rows unless the file has
under 256 blocks, then a power of two fewer rows (floor 64) until it has 256 cells. StatPopGen
gets a 256-row grid, PolarSignals (1M rows) 2,048; files of 2.1M rows or more are unchanged.
`VORTEX_PARTITION_CELLS=0` restores the block grid (experiment knob).

StatPopGen, NVMe, ratio to V1 list:

| Query   | Before (4M chunks) | After, 4M chunks | After, 1M chunks |
| ------- | ------------------ | ---------------- | ---------------- |
| q09     | 1.42x              | 0.96x            | 0.88x            |
| q10     | 1.74x              | 1.03x            | 0.95x            |
| geomean | 1.11x              | 1.02x            | 1.00x            |

Every StatPopGen query is now within 9% of V1 on NVMe.

## E14: the three-way table with the defaults (2026-12-15)

Defaults on the branch at this point: read-ahead from the average list (slack 0.1), chunks of
4M values, the finer partition grid. Ratio to V1 on the list layout; `e1-*`/`e11-*` are the V1
baselines (NVMe 5 iterations, S3 7), `e14-*` the V2 runs. "V2 flat" reads the copies written
without the list layout.

| Suite, storage      | V2 flat | V2 list | V2 list, queries above 1.05x                 |
| ------------------- | ------- | ------- | -------------------------------------------- |
| PolarSignals, NVMe  | 1.00x   | 0.85x   | q00 1.26x                                    |
| PolarSignals, S3    | 0.91x   | 0.83x   | q01 1.13x, q03 1.38x, q05 1.37x, q08 1.09x   |
| StatPopGen, NVMe    | 1.04x   | 1.02x   | q03 1.12x, q04 1.08x                         |
| StatPopGen, S3      | 0.89x   | 0.85x   | q07 1.06x                                    |
| listbench SF10, NVMe| -       | 0.84x   | see below                                    |
| listbench SF10, S3  | -       | 1.05x   | see below                                    |

- The flat layout on V2 got much closer once chunks were sized by values and the partition
  grid was fixed (StatPopGen NVMe 1.87x in E1, 1.04x now). What the list layout still buys V2:
  PolarSignals q00 (3.30x flat), q01, q03 (1.6x), q08 (1.4x) and StatPopGen q07, q08 (1.4x) on
  NVMe, that is, every query that reads part of a nested value.
- PolarSignals q05 on S3 reads no list and is as slow on the flat layout (1.54x): V2's, not
  the list's. PolarSignals q00 on NVMe was 0.60x with 1M-value chunks; 4M-value chunks give
  its narrow time range too few chunks to spread over the cores.
- listbench on NVMe, worst cells: `vectors` point lookup 1.95x, `structs` 1% range 1.73x,
  `structs` `LIMIT 10` 1.66x, `deep` 1% range 1.48x, `events` 1% range 1.37x.
- listbench on S3 is 1.05x with read-ahead and 1.10x without
  (`e14-noahead-listbench-s3-v2-list`). Single cells move by 30% between runs of the same
  binary (these three runs also overlapped test builds), so only the pattern is worth reading:
  the filtered shapes (3, 4, 5, 7: `k = 7`, `k < 10`, `k < 100`) are the slow ones, 1.0x to 1.8x.

### A nested list could finish without its read-ahead

listbench q409 (`structs`, `LIMIT 10`) failed with "A source that queues reads must block on
IO" once read-ahead was the default. `structs` holds a nested list. The inner list asks for
elements ahead of its offsets and can finish without some of them; the outer list passed those
reads on at once and then reported itself ready with reads queued. Now it passes a nested
scan's reads on only when that scan waits. `a_nested_list_finishes_without_its_read_ahead`
reproduces it exactly (it fails with that error with the fix reverted), and
`nested_lists_survive_any_shape_and_read_order` is a property test over lengths at both
levels, selections, segment sizes and the order reads complete in.

### What the average-length guess reads (listbench SF10, per query)

`VORTEX_LIST_GUESS_STATS=1`, summed over a query's list sources: segments asked for ahead,
those the element scan then used, and segments it needed that were not asked for ahead
(`/data/logs/guess/e14-nvme.txt`).

| Table, shape                        | ahead  | used   | missed |
| ----------------------------------- | ------ | ------ | ------ |
| `short`, everything                 | 8,415  | 7,273  | 7      |
| `fixed_long`, everything            | 2,735  | 1,960  | 0      |
| `structs`, everything               | 36,446 | 30,785 | 4      |
| `deep`, everything                  | 9,774  | 8,317  | 0      |
| `sparse` (mostly null), everything  | 3,342  | 2,941  | 100    |
| `heavy_tail`, everything            | 6,867  | 1,015  | 4,840  |
| `heavy_tail`, 1% range              | 69     | 0      | 55     |
| `short`, `k < 10` (scattered 1%)    | 0      | 0      | 6,483  |
| `structs`, `k < 10`                 | 0      | 0      | 29,134 |
| `events`, `k < 10`                  | 0      | 0      | 12,690 |

- Lists of even length: the guess never misses and over-reads about 15%.
- `heavy_tail`: the guess reads the wrong rows. 85% of what it reads is unused and 83% of what
  is needed is read a round late.
- Any scattered selection: the guess does not apply (a sparse mask reads few of the elements
  its rows span, and the average cannot say which), so every list takes two rounds. That is
  about half the shapes in the suite and all of the slow ones on S3.

So the guess is right for PolarSignals and StatPopGen and wrong for skewed data and for
filtered reads. An index is what covers those: next experiment.

## E15: an element index in the list layout (2026-12-15)

Owner's direction from the start ("shredding recursively + element index"), now backed by the
read-ahead statistics above: the guess covers even lists read densely and nothing else.

### Design

- **What it is.** Sparse anchors `(list, element row)`: "list `l` starts at element row `e`",
  which is `offsets[l]`. Offsets never decrease, so the lists of any run lie between the anchor
  at or before its first list and the anchor at or after its end. That is known when the plan
  is compiled, with no IO, so `ListPack::compile` registers the element segments with the
  offsets' and they are read in the same round. Nothing else in the source changed: it still
  reads the offsets, then scans exactly the element rows they name, and finds the bytes there.
- **Nested lists.** The lists of an inner list are the elements of the outer one, so the outer
  range maps through the inner index to the inner elements, at any depth, at compile time.
  The inner range a run later asks for (from exact outer offsets) is inside the one compiled
  (from the outer anchors), so it is never missed.
- **Scattered selections.** Each run of selected lists maps to its anchor interval and the
  intervals are merged into a mask on the element rows, so a filter that keeps 1% of the rows
  reads the anchor intervals that hold a kept row and no others
  (`ElementIndex::element_selection`).
- **Which lists are anchored** (`Anchors` in the list writer). The first list whose offset
  reaches each multiple of the spacing (65,536 element rows: about the rows of a flat chunk of
  elements, so finer anchors would name no fewer segments), and the list before it when that
  one holds a spacing of elements or more, so a run that ends before a huge list does not read
  it. Anchors are spaced by elements, not by lists: a column of empty lists has none and a
  column of 100,000-element lists has one per list. The element rows the index gives for a run
  start less than one spacing before the run's elements and end less than two after (property
  test `anchors_bound_the_elements_of_any_lists`).
- **Size** (the owner's objection to the footer was its size). The anchors are two packed
  varint fields of deltas in `ListLayoutMetadata` (tags 2 and 3), about 5 bytes an anchor. A
  writer keeps at most 4,096 anchors per list (about 20 KB); past that it doubles the spacing
  and drops the anchors the wider spacing would not have recorded. A reader that does not know
  the fields reads the same lists (wire contract: an ignorable metadata field under the same
  layout ID). List zero is always anchored, which tells an indexed list from one without.

  | File                         | Layout before | Layout after | Whole footer |
  | ---------------------------- | ------------- | ------------ | ------------ |
  | PolarSignals (2 list levels) | 62.1 KB       | 70.4 KB      | +8%          |
  | StatPopGen SF100             | 1,014 KB      | 1,052 KB     | +2.6%        |
  | listbench `heavy_tail`       | 185.6 KB      | 199.8 KB     | +5%          |
  | listbench `structs`          | 478.0 KB      | 511.1 KB     | +4%          |
  | listbench `events` (4 lists) | 120.1 KB      | 154.2 KB     | +18%         |

- **Fallback.** A list without an index still reads ahead by the average-length guess.
  `VORTEX_LIST_INDEX=off` ignores the index and `VORTEX_LIST_INDEX=<n>` keeps every `n`-th
  anchor (experiment knobs, for measuring coarser indexes without rewriting data).
  `VORTEX_LIST_ANCHOR_ELEMENTS` and `VORTEX_LIST_MAX_ANCHORS` override the writer's defaults.

The old files are kept in `/data/noindex` (same segments byte for byte; only the layout
flatbuffer differs).

### Read-ahead with the index (listbench SF10, all 115 queries)

`/data/logs/guess/e15-nvme.txt`: 588,820 segments asked for with the offsets, 492,417 used by
that list source, **0 missed** (the guess: 1,067,282 missed). The 16% not used by the source
that asked are mostly the segments at the edges of a 65,536-row morsel, which its neighbour
uses: morsels of a chunk share the chunk's reads.

### Results (`e15-*`; V1 re-run on the rewritten files in the same session)

Ratio to V1 list, geomean, and the queries more than 5% behind:

| Suite, storage      | Guess (E14) | Index (E15) | Index, queries above 1.05x                        |
| ------------------- | ----------- | ----------- | ------------------------------------------------- |
| PolarSignals, NVMe  | 0.87x       | 0.86x       | q00 1.20x, q03 1.08x                              |
| PolarSignals, S3    | 0.83x       | 0.80x       | q00 1.06x, q01 1.13x, q03 1.14x, q05 1.35x        |
| StatPopGen, NVMe    | 1.00x       | 1.01x       | q02 1.07x, q07 1.07x                              |
| StatPopGen, S3      | 0.85x       | 0.86x       | q07 1.06x                                         |
| listbench SF10, NVMe| 0.84x       | 0.85x       | `LIMIT 10` on nested tables, see below            |

(The E14 column is recomputed against the same V1 runs.) Bytes read over the whole S3 run:
PolarSignals 7.79 GB (guess) and 7.81 GB (index), V1 7.78 GB; StatPopGen 4.38 GB and 4.58 GB,
V1 5.16 GB. GETs: PolarSignals 1,778 against V1's 4,705; StatPopGen 1,410 against 6,662.

On the two suites the index changes nothing measurable: their lists are even and read densely,
which is the case the guess already handled. What it changes is in listbench.

**listbench on simulated S3.** Single cells are not readable: the same V1 binary run twice
differs by a median of 7% a cell, 32% at the 90th percentile (3 iterations, and the first
iteration of a query is often 2x the others). Grouped by shape and taking each query's fastest
iteration, ratio to V1 (`e15` V1 run):

| Shapes                                   | Queries | No read-ahead | Guess | Index |
| ---------------------------------------- | ------- | ------------- | ----- | ----- |
| everything (0, 20)                       | 13      | 1.28x         | 1.11x | 1.10x |
| 1% range (1, 21)                         | 13      | 0.97x         | 0.93x | 0.86x |
| one row (2)                              | 9       | 0.95x         | 0.77x | 0.75x |
| filtered (3, 4, 5, 7, 30, 32, 41, 43)    | 41      | 1.11x         | 1.27x | 1.06x |
| `LIMIT 10` (9)                           | 9       | 0.92x         | 0.50x | 0.58x |
| lengths and nulls (6, 8, 10)             | 27      | 1.20x         | 1.12x | 1.15x |
| all                                      | 115     | 1.10x         | 1.05x | 0.99x |

- Filtered reads are where the index pays: the guess was *worse* than no read-ahead there
  (1.27x against 1.11x; it does not apply to a scattered selection, and the filter stage's
  announcement of the unfiltered guess seems to cost), the index is 1.06x.
- Ranges and single rows improve a little; `LIMIT 10` gets worse (0.50x to 0.58x), and on NVMe
  `LIMIT 10` on the nested tables went from 4.2 to 6.2 ms (`structs`), 1.6 to 2.9 ms (`deep`),
  3.9 to 6.4 ms (`events`); V1 takes 2.5, 1.8 and 3.8 ms. A read of ten rows now reads
  everything between the anchors around them, up to three spacings of elements, and at the
  next level down everything between the anchors around *those*: the over-read multiplies
  with depth. Next: read only what a short run of lists probably holds.
- Full scans and length scans are 10-15% behind V1 on S3 whatever the read-ahead. That is not
  the list's: see the trace below.

### Why big scans trail V1 on S3: request size

`short`, `SELECT v`, three iterations, simulator trace (`/data/logs/trace/e15-lb0-*.tsv`). Both
engines keep the object store's 192 request slots per file full (in-flight p50 188). What
differs is what a slot carries:

| GET size      | V1 GETs | V1 bytes | V2 GETs | V2 bytes | cost p50 | MB/s per slot |
| ------------- | ------- | -------- | ------- | -------- | -------- | ------------- |
| under 128 KiB | 729     | 75 MB    | 1,697   | 177 MB   | 28 ms    | 4             |
| 128-512 KiB   | 2,346   | 758 MB   | 3,059   | 924 MB   | 30 ms    | 10            |
| 0.5-1 MiB     | 700     | 555 MB   | 1,911   | 1,602 MB | 32 ms    | 25            |
| 1-2 MiB       | 811     | 1,225 MB | 843     | 1,167 MB | 36 ms    | 40            |
| 2-4 MiB       | 312     | 882 MB   | 59      | 180 MB   | 48-60 ms | 50-60         |
| 4-8 MiB       | 144     | 823 MB   | 42      | 230 MB   | 73-85 ms | 65-80         |
| 8-16 MiB      | 50      | 549 MB   | 3       | 29 MB    | 93-113 ms| 100           |

V2 reads 11% fewer bytes in 50% more GETs. A request costs about 28 ms however small it is, so
when the slots are the limit, a larger request moves more bytes through each: V1 puts 46% of
its bytes in GETs over 2 MiB, V2 10%.

Where V2's small requests come from: a projection chunk without a filter is at most 65,536
rows (`MAX_ROWS_PER_CHUNK`), which for a column of short lists is 1.6 MB, and its offsets and
its elements are too far apart in the file to coalesce, so a chunk is two or three GETs of half
a megabyte. The coalescer merges a request with the requests registered beside it when it is
first polled; requests then wait for a slot already cut, and a neighbour that arrives while
they wait cannot join them (`ReadDriver::pending`).

The opposite happens on PolarSignals q01 and q03 (E12): there a chunk is 16,384 rows of heavy
nested lists, all of it requested at once, so the coalescer builds 16 MiB GETs while most of
the 192 slots sit idle, and a 16 MiB GET takes about 300 ms. One fixed cap cannot be right for
both: with idle slots a request should be small and there should be many, with full slots it
should be as large as allowed. (Real S3 from this instance, single stream, `curl` on a public
object: transfer after first byte about 20-50 ms for 4 MiB, 130-190 ms for 8 MiB, 150-340 ms
for 16 MiB, so the simulator's cost for large GETs is not an artifact.)

`SUM(array_length(v))` (shape 6) reads the same bytes as `SELECT v`: DataFusion evaluates the
length above the scan, so it is a full scan on both engines.

## E16: is the chunk budget the reason small chunks are slow on S3?

A chunk holds one of the driver's 128 slots while it waits for its reads, so E11 chose 4M-value
chunks for S3 and paid for it on NVMe, where PolarSignals q00 wants more, smaller chunks. If the
budget counted values rather than chunks, 1M-value chunks would get 512 slots. No code, two
knobs (`VORTEX_SCAN_CHUNK_VALUES`, `VORTEX_SCAN_CHUNK_BUDGET`), ratio to V1 list (`e15` V1):

| Suite, storage     | 4M values, 128 slots | 1M values, 128 slots | 1M values, 512 slots |
| ------------------ | -------------------- | -------------------- | -------------------- |
| PolarSignals, NVMe | 0.86x (q00 1.20x)    | 0.79x                | 0.80x (q00 0.62x)    |
| PolarSignals, S3   | 0.80x (q00 1.06x)    | 0.84x                | 0.85x (q00 1.20x)    |
| StatPopGen, NVMe   | 1.01x                | 1.00x                | 1.02x                |
| StatPopGen, S3     | 0.86x                | 1.13x                | 0.83x                |

- StatPopGen on S3: yes. With the slots scaled, small chunks are as good as large ones.
- PolarSignals on S3: no. Small chunks are 5% worse with either budget (q00 1.06x to 1.20x,
  q08 1.05x to 1.18x, q11 0.42x to 0.61x). Its queries filter, so a chunk is two rounds
  (predicates, then projection), and a query is as slow as its slowest GET: four times the
  chunks is four times the draws from a latency distribution whose p99 is 2.7x its median.
- So one chunk size is not right for both storages: local disk wants about 1M values a chunk
  (the unit of parallel compute), object storage wants about 4M (the unit of IO), and
  PolarSignals q00 moves 2x between them on NVMe. Open: size chunks by where the file is, or
  let a chunk's compute run on several tasks while its reads stay together.

## E17: a short run of lists reads what it probably holds

With the index, a selection reads every element row between the anchors around it: under one
anchor spacing before and under two after. For ten lists that is far more than they hold, and
the lists of a nested list are the elements of the list around it, so the over-read multiplies
at each level down. E15 showed it: `LIMIT 10` on the nested tables got slower on NVMe than
with the average-length guess (structs 4.2 to 6.2 ms, events 3.9 to 6.4 ms).

Change: for one contiguous run of lists, estimate the rows it holds by taking the lists between
two anchors to be equally long, pad the estimate by `max(len/8, 2048)` rows, and read that
when it is under half of what lies between the anchors. A list that proves the estimate wrong
reads the rest a round later, through the path a file without an index uses.
`VORTEX_LIST_INDEX_EXACT` restores reading everything between the anchors.

Read-ahead over all 115 listbench queries: 5 segments missed (three queries on the
heavy-tailed table), against 0 when reading everything. A first version also narrowed every
run of a scattered selection: 442 misses, 28% of the list sources of the heavy-tailed table's
filtered queries took a second round, so it was limited to one run.

Timings (`e17-*`, ratio to V1 list; S3 listbench is shapes 1, 2, 9 at 7 iterations, minimum):

| Shape, storage        | Everything between anchors | Narrowed |
| --------------------- | -------------------------- | -------- |
| LIMIT 10, S3          | 0.58x                      | 0.51x    |
| 1% range, S3          | 0.88x                      | 0.86x    |
| one row, S3           | 0.78x                      | 0.79x    |
| LIMIT 10, NVMe (E18)  | 1.00 (base)                | 0.78     |

Nothing else moves outside the noise: PolarSignals NVMe 0.865x (0.862x), StatPopGen NVMe
1.003x (1.011x). The gain is real but narrow: `LIMIT` and short ranges on nested columns.

### S3 timings are noisy: how they are compared from here on

The same query on the simulator varies by 30-50% between iterations (PolarSignals q00, V1:
236-349 ms over seven), and a run's median moves by 10-20% between runs of the same binary:
PolarSignals q05 reads no list, and its V2 median was 87 ms in `e15` and 111 ms in `e17`.
The simulator draws each GET's latency from the measured distribution, tails included, so
this is what S3 does, not an artifact. `ab.py` pools the iterations of repeated, interleaved
runs and prints the ratio of the minimums and of the medians. A difference under about 10% on
one query on S3 is not a result.

PolarSignals on S3, both V2 runs pooled against V1 (minimum, median): q00 0.99, 1.16; q01
1.18, 1.12; q03 1.42, 1.15; q05 1.37, 1.55; q08 1.04, 1.15; the other eight 0.42-1.08;
geomean 0.83, 0.83. So q01, q03, q05 and probably q08 are real gaps, and q00 is not clear.

## E18: narrow every run when the read is heavy? No.

A point lookup on the heavy-tailed table was 1.8x V1 on S3 (201 ms against 112 ms) and read
16 MB where V1 read 0.9 MB. Hypothesis: a one-row selection after a filter is one slice of a
mask, not an all-true mask, so E17 did not narrow it. Change: narrow any selection, run by
run, when everything between the anchors weighs more than 2^18 values (rows times
`values_per_row` of the elements).

Result (`e18-*`, two interleaved S3 runs of 7 iterations pooled; NVMe 3 iterations):

- The point lookup did not move: 201 ms either way. The hypothesis was wrong, see below.
- S3, filtered shapes, ratio to V1 (minimum): 1.05-1.12x narrowed, 1.06-1.11x not. No gain.
- NVMe, filtered shapes, ratio to not narrowing: 1.03-1.14x (filter 50%: 1.14x). A loss: 440
  segments missed, all on the heavy-tailed table, each a second round.

So narrowing stays limited to one run of lists (now also a single slice of a mask), and the
weight threshold is kept only so that a small read is never narrowed.

### What the point lookup was really reading

`FilterPlanner` announces the projection's segments for the chunk's rows before the filter
runs (upstream behaviour: a request registered and never polled, so that the coalescer can fold
it into a nearby read). The announcements stay for the life of the chunk. When the filter
keeps one row, the projection asks for that row's one element segment, and the coalescer folds
the announced neighbours into it up to its 16 MiB cap: 16 MB read for 0.9 MB needed. Nothing
about lists: any wide column under a selective filter over-reads this way on V2.

Fix: when the conjuncts have dropped rows, the filter planner computes the segments the rows
that are left read and withdraws the other announcements (`IoIntent::Withdraw`, which drops
the held request). `VORTEX_SCAN_WITHDRAW=off` keeps them. Trace of the lookup's data round:

| Announcements | GET for the elements | Cost   |
| ------------- | -------------------- | ------ |
| kept          | 16.16 MB             | 149 ms |
| withdrawn     | 1.80 MB              | 42 ms  |
| V1            | 0.90 MB (a round later) | 53 ms |

## E19: ablation of withdraw, narrowing and request sizing (2026-12-15)

One binary, env knobs, V1 and V2 both on the list layout. S3: PolarSignals and StatPopGen two
interleaved runs of 7 iterations pooled, listbench one run of 5 over shapes 0-5, 7, 9. NVMe: 5
iterations, listbench 3. Ratios are to **V1 at the default IO settings**, minimum then median
(`ab.py`); files `e19-*`.

Request sizing variants (IO layer, apply to V1 too):

- `cap4`: `VORTEX_COALESCE_MAX=4MiB`, the object store's coalescing cap lowered from 16 MiB.
- `late`: `VORTEX_IO_LATE`, the read driver takes requests from the coalescing stream only as
  its 192 slots free up, so a request that has to wait is cut when it is sent, with every
  neighbour registered by then, and not when it is first polled.
- `late4`, `late2`: `late` plus `VORTEX_COALESCE_LOW=4MiB|2MiB`: a coalesced read is capped at
  `polled bytes / free slots`, clamped to `[low, 16 MiB]`. Idle slots get many small reads,
  full slots get large ones.

Geomeans, simulated S3:

| Config                | PolarSignals | StatPopGen | listbench everything | filter 1/10/50%  | 1% range | LIMIT 10 |
| --------------------- | ------------ | ---------- | -------------------- | ---------------- | -------- | -------- |
| V1 default (base)     | 1.00         | 1.00       | 1.00                 | 1.00             | 1.00     | 1.00     |
| V2 default            | 0.87, 0.88   | 0.86, 0.86 | 1.14, 1.15           | 1.07-1.12        | 0.83     | 0.50     |
| V2, no withdraw       | 0.85, 0.87   | 0.85, 0.85 | 1.12, 1.18           | 1.08-1.12        | 0.83     | 0.50     |
| V2, no narrowing      | 0.86, 0.86   | 0.84, 0.86 | 1.08, 1.18           | 1.06-1.12        | 0.83     | 0.60     |
| V2 `late`             | 0.85, 0.86   | 0.85, 0.88 | 0.98, 1.10           | 1.00-1.10        | 0.83     | 0.49     |
| V2 `cap4`             | 0.73, 0.75   | 0.79, 0.77 | 0.99, 0.99           | 0.83-0.88        | 0.67     | 0.50     |
| V2 `late4`            | 0.73, 0.73   | 0.78, 0.76 | 0.88, 0.92           | 0.84-0.91        | 0.66     | 0.47     |
| V2 `late2`            | 0.72, 0.73   | 0.70, 0.68 | 0.82, 0.91           | 0.81-0.86        | 0.65     | 0.50     |
| V1 `cap4`             | 0.95, 0.95   | 0.93, 0.94 | 0.92, 0.98           | 0.92-0.97        | 0.94     | 1.00     |
| V1 `late4`            | 0.90, 0.95   | 0.93, 0.94 | 0.83, 0.87           | 0.86-0.90        | 0.91     | 1.02     |
| V1 `late2`            | 0.96, 0.95   | 0.86, 0.87 | 0.82, 0.86           | 0.79-0.81        | 0.88     | 0.97     |

Per query, the E17 gaps on PolarSignals S3 under `late2` (V2 `late2` against V1 `late2`,
minimums in ms): q00 151 against 189, q01 199 against 218, q03 195 against 228, q08 260 against
290. All four are now ahead of V1 at the same setting, and 25-35% ahead of V1 at the default.
StatPopGen q07/q08 (`SELECT *` of a point and a small range) go from 561 and 527 ms to 294 and
303 ms (V1 `late2`: 328 and 343 ms).

Still behind on S3: PolarSignals q05, 73 ms against 54 ms under every setting (see below).
listbench filtered shapes are level with V1 at the same setting (0.81-0.86 against 0.79-0.81)
and 15-20% ahead of V1 at the default.

NVMe: no IO variant moves anything (PolarSignals 0.87-0.89 for every V2 config, StatPopGen
1.02-1.04, listbench shapes within 2%), so the policy can be judged on object storage alone.
What is left on NVMe against V1: PolarSignals q00 1.29x and q03 1.12x, StatPopGen q02-q05
1.06-1.11x (minimum; medians 1.00-1.10x), listbench `LIMIT 10` 1.18x (1.44x without
narrowing).

Reading the ablation:

- **Request sizing is the largest lever on S3 and it is general.** It is worth 15-30% to V2 and
  4-14% to V1, on every suite. `late2` dominates `cap4`: equal where slots are idle
  (PolarSignals), better where they are full (StatPopGen 0.70 against 0.79, big scans 0.82
  against 0.99). `late` alone only helps big scans. The pieces want each other: cutting late
  lets full slots carry large reads, the share rule keeps idle slots from carrying one huge
  read.
- **Withdraw**: no cost anywhere, fixes the selective-filter over-read (listbench one row on
  NVMe 0.81 to 0.73, S3 0.76 to 0.70). General, small, stays.
- **Narrowing** (E17): only `LIMIT 10` moves, 0.60 to 0.50 on S3 and 1.44x to 1.18x on NVMe.
  Kept for now; it is the first candidate to delete if the `LIMIT` gap closes another way.

### PolarSignals q05: V2 spends a round on zone maps that V1 gets for free

Trace, one iteration (after the footer): V1 is two rounds, one 98 KB GET and then two GETs
(288 B, 12 KB). V2 is three: 1.3 KB (zone maps), then 0.1-1.3 KB (the filter's columns), then
12 KB (the projection). V1 creates the requests of the filter's columns when the scan starts,
so the zone-map read, which is polled first, coalesces with them: they are within 1 MiB of each
other in a 1M-row file. V2's `PrunePlanner` prefetches only the zone maps; a chunk's
`FilterPlanner` asks for the predicate segments after pruning. Every filtered V2 scan pays
this round, and it shows where a query is two rounds in all: q05 is 80 ms against 55 ms.

Not a list question. Options, none taken yet: (a) the prune planner announces the predicate
segments so the zone-map read coalesces with them, bounded in bytes, but its session is cleared
when the root retires, which races with the chunks that would use the bytes; (b) prune per
chunk in the chunk's session, losing the cheap whole-scan prune; (c) leave it: at scale V1 pays
the same round, it only wins while the whole file's predicates fit in one coalesced read.

## E20: the simplest request-sizing policy that keeps E19's win

V2 on S3, ratio to V1 at the default IO settings (minimum, median), `e20-*`, same protocol:

| Policy                              | PolarSignals | StatPopGen | listbench everything | filter 1%, 50% |
| ----------------------------------- | ------------ | ---------- | -------------------- | -------------- |
| default (16 MiB cap)                | 0.87, 0.88   | 0.86, 0.86 | 1.14, 1.15           | 1.07, 1.12     |
| `cap2` (2 MiB cap)                  | 0.70, 0.72   | 0.71, 0.69 | 0.97, 0.99           | 0.84, 0.85     |
| `low2` (share rule, no late cut)    | 0.70, 0.74   | 0.71, 0.69 | 0.97, 1.06           | 0.82, 0.85     |
| `late` + 4 MiB cap                  | 0.74, 0.73   | 0.78, 0.76 | 0.86, 0.85           | 0.83, 0.85     |
| `late1` (share rule, 1 MiB floor)   | 0.73, 0.78   | 0.71, 0.81 | 0.87, 1.01           | 0.84, 0.89     |
| `late2` (share rule, 2 MiB floor)   | 0.72, 0.73   | 0.70, 0.68 | 0.82, 0.91           | 0.81, 0.86     |
| `late2` again (this run)            | 0.74, 0.73   | 0.70, 0.69 | 0.85, 0.88           | 0.80, 0.86     |

- Where slots are idle (PolarSignals, StatPopGen) everything that keeps a read near 2 MiB is
  equal: a constant, `cap2`, is as good as the adaptive rules. 1 MiB is worse at the median.
- Where slots are full (big scans) the late cut is what helps (0.97 to 0.85), and a floor that
  can grow with the backlog is no better than `late` + a 4 MiB cap there.
- So the minimal change is two independent, small things: **cut late** (the driver takes from
  the coalescing stream only what it can start) and **a lower cap**. The share rule
  (`polled bytes / free slots`) adds nothing measurable over `late` + a constant cap between 2
  and 4 MiB. To settle between 2 and 4 MiB with the late cut: `late` + 2 MiB cap is not run
  yet.
- V1 gains from the same change (E19: 4-14%), so it is an IO-layer improvement in its own
  right, and V2 stays ahead of V1 under it.

## E21: one chunk size for both storages, now that the IO layer sizes requests

E11 and E16 found that local disk wants about 1M values a chunk and object storage about 4M,
because a chunk was also the unit of IO. With requests sized by the IO layer (`late2`), the
chunk size is swept again with the slots scaled to keep the values in flight equal (128 slots at
4M, 256 at 2M, 512 at 1M). Ratio to V1 at the default IO settings (minimum, median).

| Chunk values (slots) | PS NVMe    | PS q00 NVMe | SPG NVMe   | PS S3      | SPG S3     | listbench everything, S3 | filter 50%, S3 |
| -------------------- | ---------- | ----------- | ---------- | ---------- | ---------- | ------------------------ | -------------- |
| 4M (128)             | 0.88, 0.87 | 1.27        | 1.04, 1.01 | 0.71, 0.72 | 0.69, 0.69 | 0.85, 0.88               | 0.86, 0.85     |
| 2M (256)             | 0.83, 0.81 | 0.64        | 1.03, 1.01 | 0.70, 0.72 | 0.71, 0.68 | 0.79, 0.90               | 0.80, 0.81     |
| 1M (512)             | 0.84, 0.81 | 0.62        | 1.06, 1.03 | 0.71, 0.72 | 0.70, 0.67 | 0.74, 0.78               | 0.75, 0.71     |

listbench on NVMe: 1% range 0.98 / 0.81 / 0.72; unnest under a filter (shape 30) 0.88 / 0.98 /
1.13; nested unnest (41, 43) 0.96 / 0.95 / 1.07; StatPopGen q05 1.11 / 1.12 / 1.21.

- The storage trade-off is gone: on S3 small chunks are now as good on the acceptance suites
  and better on big scans, because a chunk's reads no longer have to be large for its GETs
  to be.
- 2M is the point that keeps what 1M wins (PolarSignals q00, short ranges) without what 1M
  loses on local disk (StatPopGen full scans, unnest: more chunks, more per-chunk overhead).
- Open: whether 2M needs the 256 slots or works with the driver's 128.

StatPopGen on NVMe is level with V1, not behind: 30 iterations of q02, q03, q05 give medians
of 38.0, 87.8, 42.7 ms against V1's 37.8-38.3, 87.3-88.5, 39.4-41.9 ms. V1's minimum is
about 5% lower because its runs vary more (38-49 ms on q05 against V2's 41-44 ms). `perf`
shows the same CPU time and the same profile on both (60% in the `IS NOT NULL` to float
conversion and the sum), and no scan knob moves it (chunk values 1M-16M, slots 32-512,
partition cells, morsel rows, index on or off). Only q05 is behind at the median, by 1-3 ms.

## E22: late cut with a constant cap, no share rule

`VORTEX_IO_LATE` with `VORTEX_COALESCE_MAX=2MiB`, V2 on S3, same protocol, ratio to V1 at the
default IO settings (minimum, median), `e22-*`:

| Config                         | PolarSignals | StatPopGen | everything | filter 1% | filter 50% |
| ------------------------------ | ------------ | ---------- | ---------- | --------- | ---------- |
| V2 `late2` (share rule), 4M    | 0.74, 0.73   | 0.70, 0.69 | 0.85, 0.88 | 0.80, 0.79 | 0.86, 0.85 |
| V2 late + 2 MiB cap, 4M        | 0.72, 0.73   | 0.71, 0.69 | 0.88, 0.93 | 0.81, 0.80 | 0.86, 0.80 |
| V2 late + 2 MiB cap, 2M (256)  | 0.72, 0.71   | 0.70, 0.68 | 0.83, 0.89 | 0.72, 0.68 | 0.78, 0.76 |
| V2 late + 2 MiB cap, 1M (512)  | 0.70, 0.71   | 0.70, 0.68 | 0.73, 0.72 | 0.67, 0.61 | 0.74, 0.69 |
| V2 late + 3 MiB cap, 4M        | 0.71, 0.72   | 0.74, 0.71 | 0.88, 0.90 | 0.79, 0.74 | 0.86, 0.82 |
| V1 late + 2 MiB cap            | 0.96, 0.96   | 0.86, 0.88 | 0.79, 0.86 | 0.81, 0.78 | 0.82, 0.80 |

The constant cap does everything the share rule did, so the share rule is deleted: the IO
change is the late cut (about fifteen lines in `ReadDriver` and `IoRequestStream`) and one
constant, the object store's coalescing cap, 16 MiB to 2 MiB. Under it V2 with 2M-value chunks
is ahead of V1 on both acceptance suites (0.72 against 0.96, 0.70 against 0.86) and level or
ahead on every listbench shape.

## E23 preparation: where a small chunk's overhead goes

`perf` on listbench q404 (`structs`, 10% filter, NVMe), 4M against 1M-value chunks: 148B
against 191B cycles. The decode work is the same; the difference is per-chunk fixed cost:

- Compiling the projection, inclusive: 4.0% of 148B against 6.5% of 191B. A filtered chunk
  compiles its projection three times: to announce its segments, to withdraw the announcements
  the filter made unnecessary (E18), and to run it. Each `ListPack` compile compiles its
  elements once more, to name the segments it reads ahead.
- Zeroed allocations (`_mi_page_malloc_zero`): 5.2B against 11.0B cycles, spread over compile,
  decode and IO submission.
- `ListSource::ready` itself: 5-7B cycles, the passes over the offsets of the 300M inner lists
  (sortedness check, rebasing, element spans). Independent of the chunk size.

With a 2 MiB cap an unneeded announcement can add at most 2 MiB to a read, so withdrawing
may no longer be worth its compile. E23 measures the candidate with and without it.

## E23: the candidate with and without withdraw, narrowing and more slots (partial)

Run with the late cut and the 2 MiB cap, which are no longer candidates (see "IO layer" in the
solution space), and stopped before its synthetic-suite S3 part. What it says that does not
depend on the IO policy (2M-value chunks; ratio to V1 list at default IO, min and median):

| Suite, storage      | 256 slots    | no withdraw  | 128 slots    | 128, no withdraw | 128, no withdraw, no narrowing |
| ------------------- | ------------ | ------------ | ------------ | ---------------- | ------------------------------ |
| PolarSignals, NVMe  | 0.82, 0.80   | 0.83, 0.81   | 0.82, 0.81   | 0.83, 0.80       | 0.83, 0.81                     |
| StatPopGen, NVMe    | 1.04, 1.02   | 1.01, 0.99   | 1.02, 1.00   | 1.02, 0.99       | 1.01, 0.99                     |
| PolarSignals, S3 r1 | 0.73, 0.70   | 0.74, 0.70   | 0.74, 0.70   | 0.75, 0.69       | 0.72, 0.69                     |
| StatPopGen, S3 r1   | 0.72, 0.68   | 0.72, 0.67   | 0.83, 0.83   | 0.81, 0.82       | 0.80, 0.82                     |

- Withdraw and narrowing move neither acceptance suite on either storage. On listbench NVMe
  narrowing is `LIMIT 10` only (1.11-1.18x with it, 1.42x without; 1 ms queries), as in E19.
- Halving the chunk needs twice the slots on S3 (StatPopGen 0.72 against 0.83): what the
  budget bounds is values in flight, as E16 found.
- NVMe gaps that no variant moves, and that are compute: `structs` full scan (q400, 1.11-1.13x,
  +40 ms), `structs` 1% range (q401, 1.23x), `events` full scan (q800, 1.10-1.13x), `vectors`
  full scan (q200, 1.08-1.19x), `deep` 1% range (q701, 1.12-1.17x).

### List offsets stay in their stored type

V1 leaves the offsets as it read them (encoded, with the rebase a lazy subtraction that runs
when the batch is exported). V2 decoded them, cast them to `u64`, checked them sorted, rebased
them into a new buffer and cast that back: four passes, each over a buffer twice the size of
the stored `u32`s. `structs` at SF 10 has 310M offsets. Now (`select` in
`list_pack/execute.rs`): one vectorized sortedness pass and one rebase pass, in the stored
type. Checksums of all 139 queries against V1 unchanged. Measured with E24.

## E24: back on default IO (2026-12-15)

`vortex-io` is upstream's. V1 list against V2 list at its defaults (4M-value chunks, 128
slots), at 2M values with 256 slots, without withdraw, and with a first version of "predicates
read with the zone maps" (every predicate of the scan when they total under 1 MiB, fetched in
the pruning round). Ratio to V1 list of the same session, min and median (`e24-*`; NVMe 7
iterations, listbench 3; S3 two rounds of 7 pooled, listbench one of 5).

| Suite, storage      | V2 default | 2M values, 256 slots | no withdraw | predicates with zone maps |
| ------------------- | ---------- | -------------------- | ----------- | ------------------------- |
| PolarSignals, NVMe  | 0.89, 0.87 | 0.84, 0.81           | 0.89, 0.88  | 0.90, 0.88                |
| StatPopGen, NVMe    | 1.03, 1.02 | 1.02, 0.99           | 1.03, 1.01  | 1.03, 1.02                |
| PolarSignals, S3    | 0.85, 0.85 | 0.87, 0.85           | 0.86, 0.87  | **0.72, 0.71**            |
| StatPopGen, S3      | 0.85, 0.85 | 0.83, 0.83           | 0.85, 0.83  | 0.81, 0.80                |

PolarSignals per query, the ones that are not level (min, median):

| Query, storage | V2 default | 2M, 256    | predicates with zone maps |
| -------------- | ---------- | ---------- | ------------------------- |
| q00, NVMe      | 1.23, 1.24 | 0.66, 0.65 | 1.30, 1.28                |
| q01, NVMe      | 1.09, 1.01 | 0.97, 0.86 | 1.10, 0.99                |
| q03, NVMe      | 1.15, 1.10 | 1.00, 0.96 | 1.15, 1.13                |
| q01, S3        | 1.51, 1.25 | 1.42, 1.21 | 1.15, 1.12                |
| q03, S3        | 1.32, 1.23 | 1.22, 1.16 | 1.21, 1.13                |
| q05, S3        | 1.36, 1.32 | 1.32, 1.38 | 1.08, 0.92                |
| q08, S3        | 1.23, 1.09 | 1.23, 1.09 | 1.09, 1.02                |

listbench SF 10 by shape:

| Shape, storage    | V2 default | 2M, 256    | no withdraw | predicates with zone maps |
| ----------------- | ---------- | ---------- | ----------- | ------------------------- |
| everything, NVMe  | 0.94, 0.92 | 0.93, 0.91 | 0.95, 0.93  | 0.96, 0.93                |
| 1% range, NVMe    | 1.07, 0.96 | 0.92, 0.83 | 1.10, 0.98  | 1.14, 1.01                |
| one row, NVMe     | 0.80, 0.69 | 0.80, 0.70 | 0.88, 0.75  | 0.93, 0.80                |
| filter 1%, NVMe   | 0.77, 0.76 | 0.76, 0.75 | 0.81, 0.78  | 0.75, 0.74                |
| `LIMIT 10`, NVMe  | 1.17, 1.15 | 1.19, 1.16 | 1.19, 1.13  | 1.16, 1.13                |
| everything, S3    | 1.11, 1.09 | 1.10, 1.09 | 1.09, 1.13  | 1.09, 1.09                |
| 1% range, S3      | 0.86, 0.85 | 0.85, 0.84 | 0.87, 0.85  | 0.80, 0.78                |
| one row, S3       | 0.70, 0.71 | 0.69, 0.73 | 0.76, 0.75  | 0.52, 0.53                |
| filter 1%, S3     | 1.03, 0.96 | 0.95, 0.91 | 1.12, 1.02  | 0.93, 0.87                |
| filter 50%, S3    | 1.12, 1.06 | 1.08, 1.00 | 1.11, 1.10  | 1.04, 0.96                |
| `LIMIT 10`, S3    | 0.48, 0.50 | 0.50, 0.51 | 0.49, 0.53  | 0.50, 0.50                |

What it says:

- **The acceptance suites are met on default IO** in geomean on both storages, with nothing
  in `vortex-io` changed: PolarSignals 0.89 and 0.85, StatPopGen 1.03/1.02 and 0.85.
- **Offsets in their stored type** closed the full-scan gaps: `structs` q400 1.11-1.13x to
  1.08x at 2M (1.18x at 4M), `events` q800 1.12x to 1.03-1.08x, `vectors` q200 1.10x to 1.01-1.03x.
- **Chunk size.** 2M values with 256 slots is at least as good as 4M with 128 everywhere and
  better on NVMe wherever a query's rows fit in fewer chunks than there are cores: PolarSignals
  q00, q01, q03 and every 1% range (`structs` q401 1.94x at 4M, 1.28x at 2M; `deep` q701 1.62x
  and 1.31x; `events` q801 1.41x and 1.02x). The slots are the shared budget of the DataFusion
  source (`4 * cores`), which every scan uses: E25 measures 2M values with the budget left alone.
- **Withdraw earns its place on default IO**: one row 0.80 to 0.88 on NVMe and 0.70 to 0.76 on
  S3, filter 1% on S3 1.03 to 1.12. (Under a 2 MiB cap it was redundant; there is no such cap.)
- **StatPopGen on NVMe is level, not behind.** q05, 40 iterations each: V1 min 38.1, median
  41.6, p90 46.6 ms; V2 min 41.7, median 43.1, p90 44.2 ms; 39.3 and 39.7 CPU-seconds. V2's
  times are tighter and its best is 3.5 ms behind V1's best. 84% of the query is `LIST_SUM`
  over `LIST_TRANSFORM(g IS NOT NULL)` (a bool-to-f64 cast, 34%, and a float sum, 23%), the
  same kernels in both engines; the scan itself is 11%.
- **Full scans on S3 are 9-11% behind V1** whatever the variant (E15: V2's unfiltered chunks
  are at most 65,536 rows, so its requests are smaller than V1's and each slot carries less).
  It is the same for flat columns and is not the list's.

### Predicates read with the zone maps: what the rule should be

V1 reads PolarSignals q05 in two rounds and V2 in three (E19): V1 registers a split's filter
reads while its pruning read is still unpolled, so the coalescer folds them into one 98 KB GET
(the small filter columns are stored 96 KB before the zone maps, which are stored immediately
before the footer: the writer flushes its small columns last). V2 prunes the whole scan before
any chunk exists, so the predicates are a round of their own.

Variants tried for the scan root (`PrunePlanner`), with traces (`/data/logs/trace/e25-*`):

| Variant | Outcome |
| ------- | ------- |
| Fetch every predicate when they total under 1 MiB (E24) | Two rounds. But a point lookup on a 100M-row table registers 25 predicate segments in each of DataFusion's 32 partition scans, 800 requests to the segment source for one kept chunk: +1.1 ms on NVMe (2.7 to 3.8 ms, 12 to 19 CPU-ms: the source's request channel under contention). |
| Announce the predicates, fetch the kept rows' after pruning | Free riders only, as V1. Racy under partitioned scans: the partition whose zone-map read is cut first carries its predicates, the others registered theirs too late and take three rounds. |
| Fetch only predicates stored within 1 MiB of the zone maps | Deterministic, two rounds on PolarSignals. Misses StatPopGen q07/q08 and single rows, whose predicates are elsewhere in the file. |
| **Start the read of predicates that span under 1 MiB and are at most 32 segments; after pruning take up the kept rows'** | Two rounds on PolarSignals q05, StatPopGen q07 and a single row of `short`. At most one more request. NVMe cost unchanged from the first variant (it is the requests, not their delivery). |

The last is on the branch as an **opt-in experiment** (`VORTEX_SCAN_PREDICATE_SPAN=1048576`),
off by default, because it changes what the engine promises: three upstream tests assert that
a scan reads the zone map and the chunks pruning keeps and nothing else
(`shared_cache_prunes_zones_once`, `nullable_struct_scan_prunes_bounds_and_preserves_parent_nulls`,
`prune_planner_handles_unprunable_scans_and_prefetches_all_zone_maps`), and with it on they read
predicates of pruned rows. It is an engine decision, not a list one. E25 measures it.

A cleaner way to the same round, for whoever owns file opening: the zone maps are the bytes
immediately before the footer in all three suites (1.3 KB, 0.6 KB, 2.5 KB), and opening already
takes two reads when the footer is over 64 KiB (65 KB then 43 KB on PolarSignals, 65 KB then
1.5 MB on StatPopGen). If the second read started a little before the footer, pruning would
need no read at all, in either engine, with nothing speculative in the scan.

**Correction (after E37):** that only helps the first open of a file. The DataFusion opener
caches the footer between queries (`open_opts.with_footer(footer)`), and with a cached footer
there is no initial read, and the segments an initial read covered are not kept with it. So
for this to remove the round on every query the footer cache would have to keep those trailing
segments too. Not built, not measured.

## E25: the predicate read-ahead as built, and 2M-value chunks without more slots

Default IO. `pred` is `VORTEX_SCAN_PREDICATE_SPAN=1048576` (start the read of predicates that
are at most 32 segments spanning under 1 MiB with the zone maps, take up the kept rows' after
pruning). Ratio to V1 list of the same session, min and median (`e25-*`; iterations as E24).

| Suite, storage      | V2 default | pred       | pred, 2M values, 256 slots | pred, 2M values, 128 slots |
| ------------------- | ---------- | ---------- | -------------------------- | -------------------------- |
| PolarSignals, NVMe  | 0.90, 0.89 | 0.90, 0.88 | 0.84, 0.82                 | 0.84, 0.82                 |
| StatPopGen, NVMe    | 1.04, 1.02 | 1.04, 1.02 | 1.04, 1.01                 | 1.03, 1.00                 |
| PolarSignals, S3    | 0.85, 0.89 | 0.80, 0.80 | 0.80, 0.80                 | 0.77, 0.80                 |
| StatPopGen, S3      | 0.87, 0.85 | 0.83, 0.81 | 0.81, 0.79                 | **0.91, 0.94**             |

| listbench shape, storage | V2 default | pred       | pred, 2M, 256 | pred, 2M, 128 |
| ------------------------ | ---------- | ---------- | ------------- | ------------- |
| everything, NVMe         | 0.94, 0.92 | 0.94, 0.93 | 0.93, 0.91    | 0.93, 0.91    |
| 1% range, NVMe           | 1.13, 1.01 | 1.14, 1.00 | 0.96, 0.85    | 0.96, 0.86    |
| one row, NVMe            | 0.83, 0.70 | 0.90, 0.78 | 0.92, 0.80    | 0.92, 0.81    |
| `LIMIT 10`, NVMe         | 1.21, 1.15 | 1.16, 1.12 | 1.19, 1.14    | 1.10, 1.14    |
| everything, S3           | 1.11, 1.11 | 1.14, 1.08 | 1.12, 1.09    | **1.45, 1.37** |
| 1% range, S3             | 0.88, 0.85 | 0.81, 0.80 | 0.81, 0.79    | 0.82, 0.78    |
| one row, S3              | 0.70, 0.69 | 0.51, 0.52 | 0.51, 0.51    | 0.52, 0.55    |
| filter 1%, S3            | 1.03, 0.97 | 0.95, 0.83 | 0.91, 0.82    | 1.02, 0.90    |
| filter 50%, S3           | 1.10, 1.08 | 1.00, 1.00 | 0.97, 1.02    | 1.12, 1.00    |

- **Predicate read-ahead**: S3 gains on every filtered shape (PolarSignals q05 1.43 to 1.15,
  q06 0.97 to 0.76, StatPopGen q07/q08 1.03/0.95 to 0.80/0.75, single rows 0.70 to 0.51); costs
  single rows on NVMe 0.83 to 0.90 (about a millisecond on the 50M and 100M-row tables, nothing
  elsewhere). Stays opt-in: see E24.
- **2M-value chunks need the doubled budget on S3** (full scans 1.45x, StatPopGen 0.91 with
  128 slots). The budget is the DataFusion source's, shared by every scan. So the default stays
  4M values with 128 slots, where nothing regresses on S3, and what that costs is on NVMe:
  PolarSignals q00 1.23x, q03 1.16x, q01 1.15x by min (0.90 geomean), and the 1% ranges of the
  nested tables. 2M values with 256 slots is better or equal on every row of both tables; it is
  two constants, one of them not this branch's.
- Why not adapt the chunk to the scan (a scan cut into at least four chunks, or chunks sized
  from the rows pruning keeps): it fixes PolarSignals, whose partitions are two chunks, but
  not `structs` q401, whose 1% is a third of one partition, and every such rule needs a
  constant that depends on how the engine partitions. What is really coupled is the engine's:
  a slot counts a chunk, the chunk is both the unit of read planning and of parallel compute,
  so local disk wants many small chunks and object storage wants much in flight. Left open
  for the engine; nothing here changes it.

## E26: how coarse can the index be, and what does reading ahead buy? (2026-12-15)

Default IO, 4M-value chunks, 128 slots. One variable at a time against `base` (the branch as
E25 left it, predicate read-ahead off). `thinN` keeps every N-th anchor (`VORTEX_LIST_INDEX=N`).
`small0` narrows a single run whatever its size (`VORTEX_LIST_SMALL_READ=0`). `exact` never
narrows (`VORTEX_LIST_INDEX_EXACT`). `noindex` ignores the index and the average-length guess:
offsets first, then exactly the elements they name, a round per list level. listbench SF 10,
ratio to V1 list, min and median (`e26-*`; NVMe 3 iterations, S3 one round of 5).

| Shape, NVMe | base       | thin2      | thin4      | thin16     | small0     | exact      | noindex    |
| ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| everything  | 0.95, 0.96 | 0.93, 0.94 | 0.93, 0.93 | 0.94, 0.94 | 0.93, 0.94 | 0.93, 0.93 | 0.92, 0.93 |
| 1% range    | 1.08, 1.03 | 1.09, 1.03 | 1.10, 1.04 | 1.11, 1.05 | 1.09, 1.03 | 1.08, 1.02 | 1.05, 1.01 |
| one row     | 0.77, 0.73 | 0.76, 0.73 | 0.75, 0.72 | 0.75, 0.72 | 0.74, 0.72 | 0.77, 0.72 | 0.75, 0.72 |
| filter 1%   | 0.76, 0.77 | 0.78, 0.78 | 0.80, 0.80 | 0.88, 0.88 | 0.76, 0.76 | 0.74, 0.75 | **0.66, 0.66** |
| filter 10%  | 0.78, 0.77 | 0.77, 0.77 | 0.78, 0.79 | 0.85, 0.84 | 0.78, 0.77 | 0.77, 0.76 | 0.74, 0.73 |
| filter 50%  | 0.83, 0.83 | 0.83, 0.82 | 0.84, 0.83 | 0.88, 0.88 | 0.82, 0.82 | 0.82, 0.82 | 0.80, 0.79 |
| `LIMIT 10`  | 1.14, 1.13 | 1.17, 1.19 | 1.19, 1.20 | 1.18, 1.16 | 1.13, 1.12 | **1.46, 1.45** | 1.11, 1.07 |

| Shape, S3   | base       | thin2      | thin4      | thin16     | small0     | exact      | noindex    |
| ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| everything  | 1.17, 1.08 | 1.14, 1.09 | 1.12, 1.05 | 1.12, 1.15 | 1.15, 1.09 | 1.15, 1.05 | **1.28, 1.23** |
| 1% range    | 0.89, 0.87 | 0.91, 0.88 | 0.89, 0.85 | 0.92, 0.86 | 0.88, 0.86 | 0.90, 0.86 | **1.04, 1.03** |
| one row     | 0.70, 0.69 | 0.69, 0.66 | 0.72, 0.67 | 0.71, 0.72 | 0.69, 0.70 | 0.70, 0.69 | **0.96, 0.95** |
| filter 1%   | 1.12, 1.03 | 1.10, 0.98 | 1.10, 0.98 | 1.18, 1.08 | 1.04, 0.96 | 1.08, 1.01 | 1.10, 0.98 |
| filter 50%  | 1.11, 1.10 | 1.15, 1.04 | 1.16, 1.11 | 1.17, 1.11 | 1.12, 1.04 | 1.19, 1.06 | 1.23, 1.15 |
| `LIMIT 10`  | 0.50, 0.50 | 0.50, 0.50 | 0.53, 0.52 | 0.52, 0.51 | 0.50, 0.52 | 0.62, 0.60 | **0.99, 0.98** |

PolarSignals geomean (NVMe 7 iterations; S3 two rounds of 7 pooled): NVMe 0.88, 0.86 in every
variant. S3: base 0.85, 0.86; thin2 0.89, 0.85; thin4 0.89, 0.87; thin16 0.87, 0.87; small0
0.87, 0.86; exact 0.87, 0.86; noindex 0.84, 0.88.

What it says:

- **The index can be 4x coarser for nothing.** A quarter of the anchors (one per 262,144 element
  rows) moves no shape on either storage beyond noise. A sixteenth costs scattered filters on
  NVMe (filter 1% 0.76 to 0.88, 10% 0.78 to 0.85): what lies between the anchors around each
  run is then most of the chunk. So the footer cost quoted in E15 can be cut by four.
- **Narrowing's size threshold does nothing** (`small0` is `base`): it can be deleted, and with
  it the `weight` argument and `SMALL_READ`.
- **Narrowing itself is `LIMIT` on nested tables**: without it `LIMIT 10` is 1.14 to 1.46 on
  NVMe and 0.50 to 0.62 on S3, all of it `structs`, `deep` and `events` (q409 43 to 61 ms, q709
  32 to 76 ms, q809 49 to 84 ms on S3), where what lies between the anchors multiplies at each
  level down. Nothing else moves.
- **On NVMe the index buys nothing, and for scattered rows it costs.** `noindex` is the best
  column of the NVMe table. Filter 1% is 0.66 against 0.76: `fixed_long` q103 3.8 ms against
  6.3, `vectors` q203 12.3 ms against 20.4. With long lists a 1% selection touches nearly every
  anchor interval, so what is read ahead is most of the chunk where the offsets name 1% of it.
- **On S3 the index is the round it saves**: one row 0.70 against 0.96, `LIMIT 10` 0.50 against
  0.99, 1% range 0.89 against 1.04, full scans 1.17 against 1.28, filter 50% 1.11 against 1.23.
  Filter 1% is level (1.12 and 1.10): there the round saved pays for the bytes read for nothing.

### On default IO, reading ahead makes heavy reads slower on S3

PolarSignals per query on S3 (ms, min / median; ratio to V1 in brackets):

| Query | V1            | base                       | noindex                    |
| ----- | ------------- | -------------------------- | -------------------------- |
| q00   | 224.4 / 266.4 | 233.0 (1.04, 1.01)         | 211.4 (0.94, 0.97)         |
| q01   | 263.2 / 385.3 | 387.9 (**1.47**, 1.11)     | 252.3 (0.96, 0.87)         |
| q03   | 270.9 / 371.7 | 339.8 (**1.25**, 1.14)     | 233.5 (0.86, 0.89)         |
| q08   | 333.6 / 385.8 | 399.5 (**1.20**, 1.25)     | 316.9 (0.95, 1.05)         |
| q02   | 195.8 / 230.3 | 100.2 (0.51, 0.58)         | 132.1 (0.67, 0.85)         |
| q10   | 222.8 / 258.9 | 104.9 (0.47, 0.59)         | 144.1 (0.65, 0.75)         |
| q11   | 228.6 / 334.6 | 107.7 (0.47, 0.43)         | 139.9 (0.61, 0.50)         |
| q12   | 92.8 / 122.0  | 58.9 (0.64, 0.65)          | 68.4 (0.74, 0.76)          |

The four queries that read `locations` for many rows, which are the four where the index is
behind V1, are ahead of V1 without it; the four that read it for few rows are the other way
round. On NVMe the two are the same to a percent.

A trace of q01 (`/data/logs/trace/e27-ps1-*`), one iteration, 332 MB of segments each:

| Engine      | GETs | Largest GET | Slowest GET | Iteration |
| ----------- | ---- | ----------- | ----------- | --------- |
| V2, base    | 48   | 16.7 MB     | 350 ms      | 380-450 ms |
| V2, noindex | 450  | 4-10 MB     | 70-150 ms   | 250-300 ms |
| V1          | 170  | 13 MB       | 190-240 ms  | 300 ms    |

The same bytes in a tenth of the requests take longer. With the index a chunk registers every
segment of `locations` at once, both list levels, and the fields of the two levels are
interleaved in the file, so the stock coalescer (1 MiB gaps, 16 MiB cap) joins them into
contiguous 16 MiB GETs, and the simulator serves a GET at about 50 MB/s. Without the index the
levels are registered a round apart, the gaps between one level's fields stay open, and the
GETs are a megabyte. V1 is in between for the same reason. Nothing is wrong in the list: the
scan says early and exactly what it needs and the IO layer does worse with it. It is E12 and
E19-E22 again (a 2 MiB cap put all four queries ahead of V1 with the index), and it is out of
scope here. What is in scope is whether a list should read ahead at all when the read is
heavy: E27.

## E27: should a heavy read go without the read-ahead? No. Should a scattered one? Yes.

### Heavy reads (`e27a-*`)

E26 suggests a size rule: read ahead only what is light, since PolarSignals' heavy queries are
faster on S3 without it. StatPopGen says otherwise. Same variants, SF 100, two S3 rounds of 5
pooled and 7 NVMe iterations, ratio to V1 list (min, median):

| Storage | base (index) | noindex    |
| ------- | ------------ | ---------- |
| S3      | 0.86, 0.83   | 1.03, 0.95 |
| NVMe    | 1.03, 1.00   | 1.03, 0.99 |

Every StatPopGen query that reads lists is 15-35% slower on S3 without the read-ahead (q01
28.8 to 47.9 ms, q05 98.8 to 124.9 ms, q07 523 to 625 ms), and its chunks are as heavy as
PolarSignals'. Its GETs are the same size either way (3.1 MB and 2.7 MB on average): one list
level, one column, so there is nothing for a later registration to keep apart, and the round
is simply lost. PolarSignals gains without the index only because its two levels happen to be
interleaved in the file. A rule keyed on the weight of the read would trade one acceptance
suite for the other on an accident of file layout, and would cost a round on every heavy read
the day the coalescer stops building 16 MiB requests. **Rejected: one round at every depth
stays**, and PolarSignals q01, q03 and q08 on S3 stay 1.2-1.5x V1 by minimum (1.1-1.25x by
median) on default IO. That gap is the IO policy's, measured in E12, E20, E22 and E26, and
not this branch's to close.

### Scattered reads

What E26 shows without an accident: when the selection is scattered, most of what the index
names is not the selection's, the read-ahead is waste on local disk (filter 1%: 0.76 with,
0.66 without) and no gain on S3 (1.12 and 1.10). Change:

- A selection that takes **under half of the lists it spans** reads its offsets first and then
  exactly what they name. Anything denser reads ahead as before. (`VORTEX_LIST_DENSE=<n>`
  moves "half" to one in `n` for the experiment.)
- The size threshold on narrowing is gone (`SMALL_READ`, the `weight` argument): E26 `small0`.
- **The average-length guess is gone** (45 lines, two knobs). A list without an index reads its
  offsets first. Every file this branch writes has the index, and no released writer writes
  the list layout by default.

Several runs of a dense selection still each read what lies between their own anchors, not
everything from the first run to the last: a writer anchors the list before a huge one, so a
selection around a huge list it did not select does not read it.

### The rule alone made filtered scans slower (`e27-*`, NVMe; the S3 half was stopped)

listbench SF 10 on NVMe, 3 iterations, ratio to V1 list. `old` reads ahead whatever the
selection (`VORTEX_LIST_DENSE=1000000000`), `new` is the rule, `noindex` is E26's.

| Shape      | old        | new        | noindex (E26) |
| ---------- | ---------- | ---------- | ------------- |
| filter 1%  | 0.74, 0.75 | 0.78, 0.78 | 0.66, 0.66    |
| filter 10% | 0.77, 0.77 | 0.83, 0.83 | 0.74, 0.73    |
| filter 50% | 0.83, 0.82 | 0.86, 0.85 | 0.80, 0.79    |

The rule reads exactly what `noindex` reads for a scattered selection, and is 15% slower than
it and 5% slower than not having the rule. Per query the loss is on the short-list tables
(`short` q03 43.4 to 49.6 ms where `noindex` is 43.9) and the gain on long lists is half of
`noindex`'s (`vectors` q203 19.8 to 16.2 ms, `noindex` 12.3).

Cause: `FilterPlanner` announces the projection's segments for the whole chunk before the
filter runs, and after it withdraws the ones the kept rows do not read (E18). A list registered
its read-ahead as chain dependencies, so the filter announced every element segment of the
chunk. Under the rule the kept rows' compile names no element at all, so all of them were
withdrawn, and then the source asked for most of them again: three requests to the segment
source per segment where `noindex` makes one (a request costs microseconds under 32 threads,
E24; a chunk of short lists has tens of element segments, and there are 1,526 chunks).

Fix (`641241450`): a source records what it reads ahead apart from its chain's dependencies
(`Compiler::register_ahead`, `Scan::segments_ahead`). A list around it still finds them and
reads them ahead; a filter neither announces nor withdraws them. Announcing them never bought
anything a filter could use: an announcement is read only when it lies within a megabyte of a
polled request, and what a selective filter then gets is E18's over-read.
`VORTEX_LIST_ANNOUNCE` restores the old behaviour. E28 measures both changes.

## E28: the read-ahead out of the filter's announcements, with and without the rule

Default IO. `old` is E25's behaviour (read ahead always, announced by the filter:
`VORTEX_LIST_DENSE=1000000000 VORTEX_LIST_ANNOUNCE=1`). `oldD` reads ahead always and is not
announced. `new` adds E27's rule (a scattered selection reads its offsets first). Ratio to V1
list of the same session, min and median (`e28-*`; NVMe 3, 7 and 5 iterations; S3 two rounds
pooled of 4, 7 and 5).

| listbench shape | NVMe old   | NVMe oldD  | NVMe new   | S3 old     | S3 oldD        | S3 new     |
| --------------- | ---------- | ---------- | ---------- | ---------- | -------------- | ---------- |
| everything      | 0.93, 0.92 | 0.93, 0.93 | 0.93, 0.92 | 1.11, 1.02 | 1.15, 1.08     | 1.09, 1.06 |
| 1% range        | 1.07, 0.98 | 1.03, 0.95 | 1.02, 0.95 | 0.87, 0.84 | **0.76, 0.75** | 0.76, 0.74 |
| one row         | 0.75, 0.72 | 0.75, 0.70 | 0.74, 0.71 | 0.69, 0.66 | 0.65, 0.69     | 0.67, 0.68 |
| filter 1%       | 0.75, 0.75 | 0.73, 0.72 | 0.67, 0.67 | 0.99, 0.97 | **0.84, 0.81** | 1.04, 0.97 |
| filter 10%      | 0.77, 0.77 | 0.77, 0.76 | 0.74, 0.74 | 1.09, 1.04 | **0.89, 0.93** | 1.12, 1.07 |
| filter 50%      | 0.81, 0.81 | 0.82, 0.81 | 0.79, 0.79 | 1.11, 1.05 | **0.95, 0.91** | 1.14, 1.06 |
| `LIMIT 10`      | 1.11, 1.07 | 1.12, 1.10 | 1.11, 1.06 | 0.48, 0.49 | 0.48, 0.49     | 0.49, 0.50 |

| Suite, storage     | old        | oldD       | new        |
| ------------------ | ---------- | ---------- | ---------- |
| PolarSignals, NVMe | 0.89, 0.86 | 0.88, 0.86 | 0.88, 0.86 |
| PolarSignals, S3   | 0.86, 0.85 | 0.83, 0.85 | 0.86, 0.84 |
| StatPopGen, NVMe   | 1.04, 1.02 | 1.04, 1.02 | 1.04, 1.02 |
| StatPopGen, S3     | 0.85, 0.84 | 0.86, 0.84 | 0.86, 0.85 |

- **Not announcing the read-ahead is the win, and it is on S3**: every filtered shape moves
  from behind V1 to ahead of it (filter 1% 0.99 to 0.84, 10% 1.09 to 0.89, 50% 1.11 to 0.95,
  1% range 0.87 to 0.76; `short` q304 594 to 391 ms, `deep` q703 476 to 289 ms, StatPopGen q08
  585 to 521 ms). An announced element segment is read when it lies within a megabyte of a
  polled predicate, in the predicate's GET, before the filter has run. It costs nothing on
  NVMe either (filter 1% 0.75 to 0.73). The same must hold for any wide flat column a filter
  announces; that is the engine's, noted here and left alone.
- **The scattered rule is rejected.** With the announcements gone it is worth 3-8% on NVMe
  filters (0.73 to 0.67 at 1%; nearly all of it `vectors` q203, 18.0 to 11.8 ms) and costs
  20% on S3 at every selectivity (0.84 to 1.04 at 1%, 0.95 to 1.14 at 50%): on an object
  store a filtered chunk is three rounds instead of two, and what the index over-reads
  travels in parallel GETs. Even `vectors` at 1%, where the read-ahead is a hundred times what
  the rows hold, is faster with it on S3 (272 ms against 307). One rule for both storages:
  **a list with an index always reads ahead.** `VORTEX_LIST_DENSE` is removed.
- Kept from E27: no size threshold on narrowing, no average-length guess.
- The index at a quarter of its anchors (`thin4`, with the rule on) is again within noise of
  the full one on every row of both tables. Without the rule, E26 puts a quarter of the
  anchors 4% behind on NVMe filters (0.76 to 0.80) and 7% up in bytes read on S3. The spacing
  stays 65,536 element rows; halving the index is there if the footer bytes matter more.

## E29: chunks of heavy rows share a slot

E16, E21 and E24 all found the same thing: a chunk is what one task computes, so local disk
wants about 1-2M values in it, and it is what holds one of the driver's slots while its reads
are in flight, so object storage wants about 4M. 2M-value chunks with twice the slots was the
best setting everywhere, but the slots are the DataFusion source's (`4 * cores`), shared by
every scan, and not this branch's to double.

Change (`96f077234`): the two sizes are two constants. A chunk aims at `CHUNK_VALUES` (2M) and
a slot carries `SLOT_VALUES` (4M). A scan whose rows are heavy enough for the value cap to cut
its chunks runs `slot_rows / chunk_rows` consecutive chunks in each slot it takes: the first
chunk to run acquires the slot, the last to end releases it (`SharedSlot` in the scan driver,
30 lines). A scan of light rows has chunks that fill a slot and behaves exactly as before, and
the budget, its size and what it counts are untouched.

Default IO. `base` is one 4M-value chunk a slot (`VORTEX_SCAN_CHUNK_VALUES=4194304`), `share2`
the new default, `share4` 1M-value chunks four to a slot. Ratio to V1 list of the same
session, min and median (`e29-*`; iterations as E28).

| Suite, storage     | base       | share2         | share4         |
| ------------------ | ---------- | -------------- | -------------- |
| PolarSignals, NVMe | 0.89, 0.86 | **0.83, 0.80** | 0.82, 0.80     |
| PolarSignals, S3   | 0.85, 0.85 | 0.83, 0.86     | **0.77, 0.80** |
| StatPopGen, NVMe   | 1.03, 0.99 | 1.02, 0.99     | 1.05, 1.00     |
| StatPopGen, S3     | 0.86, 0.84 | 0.84, 0.83     | 0.85, 0.83     |

| listbench shape, storage | base       | share2         | share4     |
| ------------------------ | ---------- | -------------- | ---------- |
| everything, NVMe         | 0.91, 0.90 | 0.90, 0.88     | 0.92, 0.90 |
| 1% range, NVMe           | 0.99, 0.94 | **0.83, 0.78** | 0.74, 0.71 |
| filter 1%, NVMe          | 0.71, 0.72 | 0.71, 0.72     | 0.75, 0.74 |
| filter 10%, NVMe         | 0.76, 0.76 | 0.78, 0.77     | 0.83, 0.81 |
| filter 50%, NVMe         | 0.82, 0.84 | 0.83, 0.84     | 0.87, 0.88 |
| unnest under a filter (30), NVMe | 0.88, 0.90 | 0.99, 1.00 | 1.09, 1.08 |
| `LIMIT 10`, NVMe         | 1.14, 1.11 | 1.11, 1.11     | 1.13, 1.12 |
| everything, S3           | 1.07, 1.04 | 1.10, 0.94     | 1.09, 0.97 |
| 1% range, S3             | 0.78, 0.73 | 0.77, 0.74     | 0.77, 0.74 |
| filter 1%, S3            | 0.86, 0.84 | 0.87, 0.83     | 0.89, 0.82 |
| filter 50%, S3           | 0.94, 0.93 | 0.90, 0.94     | 0.89, 0.86 |

PolarSignals per query, the ones that were behind V1:

| Query, storage | base       | share2     | share4     |
| -------------- | ---------- | ---------- | ---------- |
| q00, NVMe      | 1.25, 1.30 | 0.68, 0.69 | 0.60, 0.65 |
| q01, NVMe      | 1.12, 0.97 | 1.00, 0.87 | 1.05, 0.89 |
| q03, NVMe      | 1.18, 0.98 | 1.06, 0.90 | 1.02, 0.89 |
| q01, S3        | 1.31, 1.21 | 1.13, 1.00 | 0.87, 0.91 |
| q03, S3        | 1.20, 1.10 | 1.10, 1.09 | 0.81, 0.98 |
| q08, S3        | 1.25, 1.22 | 1.22, 1.31 | 0.94, 1.08 |
| q05, S3        | 1.32, 1.41 | 1.34, 1.45 | 1.36, 1.49 |

- **Sharing keeps on S3 what 4M-value chunks had** (every S3 row is level or better) and
  gives local disk the finer cut: PolarSignals on NVMe 0.89 to 0.83, q00 from 25% behind V1
  to 32% ahead, 1% ranges 0.99 to 0.83 (`structs` q401 18.1 to 13.0 ms, `events` q801 10.5 to
  7.7 ms).
- **Four to a slot is better still for PolarSignals** (S3 0.77, with q01, q03 and q08 all
  ahead of V1: a chunk's registration is then small enough that the coalescer's GETs are)
  **and worse for filtered scans of heavy rows on NVMe** (filter 10% 0.76 to 0.83, unnest
  under a filter 0.88 to 1.09, StatPopGen q05 1.09 to 1.20): every chunk compiles its
  projection, and four times the chunks is four times that. Two is the default; it loses
  nothing on S3 and 0-10% on those shapes (`structs` q404 159 to 170 ms).
- Still behind V1: PolarSignals q05 on S3 (the predicate round, E24: opt-in), q08 on S3 (the
  16 MiB GETs, E26), and 1% ranges of `structs` and `deep` on NVMe (1.21x and 1.24x: one
  third of a partition is still one or two chunks).

### E30: a compile that only lists dependencies skips the read-ahead (`849a4c8fa`)

A filtered chunk compiles its projection three times (E23): to announce, to withdraw and to
run. Since E28 the first two do not use what a list reads ahead, so the list no longer
compiles its elements to work it out (`Compiler::wants_ahead`). NVMe, 5 iterations, ms:
`events` q804 62.0 to 59.9 (4M) and 67.8 to 59.3 (2M), q841 93.6 to 88.2 and 99.3 to 93.7,
`structs` q404 174.5 to 169.8 at 2M. A few percent of the per-chunk cost, which is what small
chunks pay.

Also in that commit: the golden file of the list layout's metadata bytes
(`vortex-layout/goldenfiles/list.metadata`, required by the wire-contract doc and missing on
`develop`), and `list_layouts_return_an_error`, upstream's test that V2 rejects list layouts
and which this branch had left failing, is replaced by one that scans a list layout with and
without a filter.

### Correctness on the E29 tree

`VORTEX_BENCH_CHECKSUM=1`, V1 against V2, NVMe, the three suites (139 queries): every row
count equal, 128 hashes equal. The 11 that differ are the nine `LIMIT 10` shapes (no `ORDER
BY`) and the two sums of doubles over an unnest (`structs` 31, `events` 43), whose last bits
follow the order of the batches: V1 gives two different hashes for `structs` 31 in three runs
of its own.

## E31: where a small chunk's time goes, and a floor under the rows of a chunk

Four chunks to a slot (E29) puts PolarSignals' last S3 queries ahead of V1 and costs filtered
scans of heavy rows 5-20% on NVMe. Profiles of `structs` shape 30 (unnest under a 10% filter)
at 4M and at 1M values a chunk, 20 iterations, `perf` at 1999 Hz:

- 187 ms against 226 ms, and 25% more CPU. No one function: array trees deserialized from
  their segments once per chunk (`SerializedArrayView::decode`, the stats sets with them),
  slices, the projection compiled, requests submitted. Zeroed allocations double (3.7% to
  6.0% of a larger total). A chunk's fixed cost is by segment touched, and a table of structs
  in lists touches many. Nothing to fix in the list source; two to a slot stays.
- Decoding the offsets is 19% of the query at either size: they are RLE over delta over 4-bit
  packing, decoded whole for the span of a chunk's selected lists, because a delta cannot be
  decoded sparsely. V1 pays the same.

The same profile of StatPopGen q07 (`SELECT *` of one variant) found a real one:

- The scan cut 64-row chunks, the floor E9 set without measuring it: `SELECT *` of that table
  reads over 32,000 values a row. Pruning keeps one 8,192-row zone, so 128 chunks each
  compiled the projection, announced its segments (27% of the query's CPU was creating and
  dropping those requests) and set up the filter, to find one row.
- 3% of its CPU was this branch's experiment knobs calling `getenv` in `ListPack::compile`.

| StatPopGen, NVMe, 15 iterations, to V1 (min, median) | 64 rows    | 512 rows   | 4,096 rows |
| ---------------------------------------------------- | ---------- | ---------- | ---------- |
| q07 one variant                                      | 1.01, 1.03 | 0.95, 0.93 | 0.95, 0.93 |
| q08 a 700 bp window                                  | 1.03, 1.03 | 0.96, 0.94 | 0.95, 0.94 |
| q10 no pushed filter                                 | 1.06, 1.00 | 1.05, 1.03 | 1.04, 0.93 |

Change (`8e951023f`): `MIN_ROWS_PER_CHUNK` is 512. No other table of the three suites is cut
that small (listbench `long` is cut at 512 rows, PolarSignals at 4,096), so nothing else
moves. The cost of a chunk is by column and the cut is by value, so a floor in rows is what
keeps the two apart; 512 and 4,096 measure the same, and 512 keeps an unfiltered chunk of
such rows nearest its 2M values.

Removed in the same commit, as settled: the predicate read-ahead (E24/E25; opt-in, and the
engine owners' call: `git show 02f9c19dc:vortex-scan/src/execution/prune.rs` has it),
projection pieces as planners (E7), the output-row, chunk-budget and list-announce knobs, and
the read-ahead counters. `prune.rs`, `projection.rs` and the DataFusion source are upstream's
again. The three knobs left on a per-chunk path are read once.

### The cleaned tree against V1, and the withdraw ablated again (`e31-*`)

`new` is `8e951023f`; `nowd` is the same with `VORTEX_SCAN_WITHDRAW=off`. Ratio to V1 list of
the same session, min and median; S3 is two pooled rounds.

| Suite, storage     | new        | no withdraw |
| ------------------ | ---------- | ----------- |
| PolarSignals, NVMe | 0.83, 0.80 | 0.83, 0.80  |
| PolarSignals, S3   | 0.80, 0.83 | 0.84, 0.84  |
| StatPopGen, NVMe   | 1.01, 0.99 | 1.00, 0.98  |
| StatPopGen, S3     | 0.80, 0.78 | 0.79, 0.79  |

| listbench shape, storage | new        | no withdraw |
| ------------------------ | ---------- | ----------- |
| everything, NVMe         | 0.93, 0.90 | 0.93, 0.90  |
| 1% range, NVMe           | 0.85, 0.80 | 0.84, 0.79  |
| one row, NVMe            | 0.68, 0.67 | 0.69, 0.66  |
| filter 1%, NVMe          | 0.71, 0.71 | 0.69, 0.70  |
| filter 10%, NVMe         | 0.76, 0.76 | 0.75, 0.76  |
| filter 50%, NVMe         | 0.81, 0.80 | 0.81, 0.80  |
| `LIMIT 10`, NVMe         | 1.08, 1.12 | 1.10, 1.09  |
| everything, S3           | 1.11, 1.03 | 1.10, 1.05  |
| 1% range, S3             | 0.77, 0.77 | 0.78, 0.76  |
| one row, S3              | 0.67, 0.70 | 0.67, 0.70  |
| filter 1%, S3            | 0.82, 0.76 | 0.85, 0.77  |
| filter 50%, S3           | 0.95, 0.90 | 0.92, 0.85  |
| `LIMIT 10`, S3           | 0.51, 0.53 | 0.54, 0.54  |

- **The chunk floor**: StatPopGen q07 and q08 are 0.94 and 0.95 on NVMe (1.02 and 1.07 in
  E29) and 0.64 and 0.66 on S3; the suite on S3 goes from 0.84 to 0.80.
- **Withdraw no longer earns its place.** E24 measured 8-10% on single rows, but what it
  withdrew then was mostly the element segments a list had registered, and since E28 a list
  does not register them. Nothing above is outside the noise. Removed (next commit), and with
  it the branch's only change to `vortex-io`; `filter.rs` and `io.rs` are upstream's again.
- Still behind V1 in the acceptance suites: StatPopGen q04 and q05 on NVMe (1.07 and 1.11 by
  min, 1.06 and 1.05 by median), PolarSignals q05 on S3 (1.48, 1.39: the predicate round) and
  q01 and q08 on S3 by median (1.22 and 1.13; 1.05 and 0.95 by min).

## E32: a slot is 4M values for every scan that reads lists, and only for those

E31's S3 geomeans hid one table: a full scan of `sparse` (100M rows, 60% null and 30% empty
lists) took 400 ms against V1's 186 ms, and had since E29. Its rows are light, so its chunks
are the engine's 65,536 rows, 1,526 of them; the DataFusion source has 128 slots and each of
the 32 partitions one of its own, and a chunk on S3 costs a round of 30 ms however small it
is: ten waves. Chunks of 1M rows (`VORTEX_SCAN_CHUNK_ROWS`) run it in 131 ms.

It is not the list layout's: V2 on the flat-layout copy of the table takes 393 ms where V1
takes 113 ms. The engine sizes a chunk in rows, so a narrow scan fills a slot with far less
than a wide one does.

Two changes (`ab9249bff`), both to the rule this branch added in E9 and E29 and to nothing of
the engine's:

- **Chunks that make up a slot share it, light or heavy.** E29 applied this only to chunks
  the value cap had cut. Now a slot carries `SLOT_VALUES` (4M) for any scan that reads
  lists: `sparse` runs 64 chunks a slot.
- **Only scans that read lists are sized by values** (`values_per_row` reports whether it
  met a list). Since E9 a projection of more than 32 flat columns had also been cut smaller
  than upstream cuts it, which nothing here measured. A scan without lists now gets exactly
  upstream's chunks and slots. `VORTEX_SCAN_WEIGH=all` applies the rule to every scan, to
  measure it.

`e32-*`, the tree without withdraw and with both changes, to V1 list of the same session (min,
median; S3 two pooled rounds):

| Suite, storage     | E31        | E32            |
| ------------------ | ---------- | -------------- |
| PolarSignals, NVMe | 0.83, 0.80 | 0.81, 0.80     |
| PolarSignals, S3   | 0.80, 0.83 | 0.82, 0.86     |
| StatPopGen, NVMe   | 1.01, 0.99 | 1.01, 0.96     |
| StatPopGen, S3     | 0.80, 0.78 | 0.78, 0.77     |

| listbench shape, storage | E31        | E32            |
| ------------------------ | ---------- | -------------- |
| everything, NVMe         | 0.93, 0.90 | 0.92, 0.92     |
| 1% range, NVMe           | 0.85, 0.80 | 0.81, 0.75     |
| one row, NVMe            | 0.68, 0.67 | 0.67, 0.66     |
| filter 1%, NVMe          | 0.71, 0.71 | 0.67, 0.67     |
| filter 10%, NVMe         | 0.76, 0.76 | 0.75, 0.76     |
| filter 50%, NVMe         | 0.81, 0.80 | 0.79, 0.79     |
| `LIMIT 10`, NVMe         | 1.08, 1.12 | 1.15, 1.12     |
| everything, S3           | 1.11, 1.03 | **0.87, 0.78** |
| 1% range, S3             | 0.77, 0.77 | 0.73, 0.75     |
| one row, S3              | 0.67, 0.70 | 0.70, 0.73     |
| filter 1%, S3            | 0.82, 0.76 | **0.74, 0.75** |
| filter 50%, S3           | 0.95, 0.90 | **0.77, 0.77** |
| `LIMIT 10`, S3           | 0.51, 0.53 | 0.49, 0.50     |

Full scans on S3 by table (min, median): `short` 1.21 to 0.67, `heavy_tail` 1.17 to 0.87,
`strings` 1.21 to 1.00, `sparse` 2.16 to 0.67. Every table is now ahead of V1 or level, but
`structs` (1.33, 1.18).

### Why `structs` trails on S3: request size, with every connection busy

GET trace of `structs` shape 0 (`/data/logs/trace/e33-q400-*.tsv`):

| Scan                              | Mean GET | Median GET | GETs in flight (median of 192) |
| --------------------------------- | -------- | ---------- | ------------------------------ |
| V1                                | 2.7 MB   | 1.15 MB    | 178                            |
| V2, 2M-value chunks (default)     | 1.4 MB   | 0.66 MB    | 187                            |
| V2, 1M-value chunks               | 1.3 MB   | 0.74 MB    | 188                            |
| V2, 262,144-row chunks (64M values) | 12.0 MB | 16.0 MB    | 185                            |

The object store's 192 connections are busy the whole scan in every row, so the slots are not
what limits it: the bytes each request brings are. A chunk asks for its segments when it
starts, a connection is free within milliseconds, and the request leaves before the next
chunk's neighbours could join it. With 262,144-row chunks the scan takes 974 ms against
V1's 915 ms (1.06, 0.92), where the default takes 1,282 ms. PolarSignals is the opposite case
(E26, E29): its queries read a few hundred megabytes, the connections are not all busy, and a
large request is latency. What a request should hold depends on whether the connections are
busy, which is the read driver's to know and not a chunk's (E19-E22 measured that policy;
out of scope here).

### The same rule on flat-layout data (`e32f-*`): evidence for the engine's owners

V2 against V1 on the flat-layout copies of the nine tables, shapes 0 and 5, and V2 with the
rule applied to every scan (`VORTEX_SCAN_WEIGH=all`); geomean of 18 queries, min and median:

| Storage | V2, as upstream | V2, a slot is 4M values |
| ------- | --------------- | ----------------------- |
| S3      | 1.26, 1.16      | 1.10, 1.03              |
| NVMe    | 1.15, 1.15      | 1.14, 1.16              |

`sparse` on S3: 3.25x V1 as upstream, 1.01x with the rule. So upstream's V2 leaves S3
throughput unused on narrow scans, and sharing slots by values recovers it at no cost on
NVMe. It is not turned on for scans without lists: that is every scan's concurrency, and the
engine owners' decision. (On NVMe, V2 is 1.4-1.6x V1 on four of the flat tables with or
without the rule: lists inside flat chunks, not this branch's subject.)

### StatPopGen's full scans on NVMe: level at the median, 7% behind at the best run

q02 to q06 are 1.01-1.11 of V1 by min and 0.96-1.03 by median in every session since E24.
20 iterations at 1M, 2M and 4M values a chunk give the same numbers (8M, a chunk a partition,
is 1.2x), so it is not the chunk size. Profiles of q02 and q05, 30-40 iterations each scan:

- The work is the same to within 2%: q02 is `take_byte_records` and `fill_records` (dictionary
  codes to genotypes), q05 is a pushed-down `list_sum(list_transform(GT, g IS NOT NULL))`
  that spends 35% of the query turning bits into doubles one at a time and 25% summing them,
  on either scan.
- V2 uses 8% more CPU, and no symbol holds it: zeroed allocations under Pivco decoding are
  the largest (1.6 to 2.6 billion cycles of 95), then a tail of compiles, array-tree
  deserialization and `arc_swap` bookkeeping in Patched arrays, each a tenth of a percent.
- V1's runs vary more (q02: min 34.1, median 38.9 ms) than V2's (36.3, 36.3).

Nothing here is the list source's to fix.

## E34: nested TPC-H, a suite nothing here was tuned on

`tpch-nested` (the repository's port of DataFusion Comet's nested benchmark: every table's
non-key columns in a one-element `list<struct>`, the 22 TPC-H queries with an unnest) is pinned
to V1 in CI because V2 could not read list layouts. SF 10, generated with this branch's writer
(2.0 GB of Vortex), DataFusion, 5 iterations (`e34-*`):

| Engine, storage  | V2 list to V1 list (geomean of 22; min, median) | Behind V1 by 5% or more                   |
| ---------------- | ----------------------------------------------- | ----------------------------------------- |
| DataFusion, NVMe | 0.90, 0.90                                      | q22 (1.03, 1.09; 38 ms)                   |
| DataFusion, S3   | 1.03, 1.04 (two pooled rounds)                  | 13 of 22; q12 1.32, q13 1.35              |
| DuckDB, NVMe     | 0.92, 0.92                                      | q22 (1.06, 1.05; 55 ms)                   |

Row counts and hashes of all 22 queries are equal between V1 and V2 on DataFusion. DuckDB on
the V2 scan is the first run of list layouts through a second engine's driver; it needed no
change.

On S3 the suite depends on E32: with slots that carry one 65,536-row chunk each
(`VORTEX_SCAN_SLOT_VALUES=200000`) q01, q03 and q12 take 2.5-3.1x V1's time, and with E32's
sharing 0.9-1.2x. What is left is request size again, this time with the connections idle
(GET trace of q13, `/data/logs/trace/e34-q13-*.tsv`):

| Scan | GETs a run | Read   | Median GET | Largest GETs      | Run                                    |
| ---- | ---------- | ------ | ---------- | ----------------- | -------------------------------------- |
| V1   | 127        | 342 MB | 1.18 MB    | 9 MB at p90       | 290 ms                                 |
| V2   | 88         | 331 MB | 0.40 MB    | 16.6 MB at p90    | 400 ms: footer, then the slowest GET   |

V2 asks for a whole 170 MB file of `orders` in the same instant, which the coalescer turns
into twelve requests of 10-17 MB that take 150-280 ms each; V1's requests arrive piecemeal
and stay mid-sized. It is E26's observation about PolarSignals q01 and q08, and the mirror
image of `structs` in E32, where the connections were all busy and V2's requests were too
small. In both, V2 states its reads earlier and more completely than V1 does and the stock
coalescer turns that into the wrong request size. The read driver's, as E32 says.

### Correctness on the E32 tree

The three suites again after E31 and E32's changes: 139 row counts equal, 129 hashes equal,
and the ten that differ are the nine `LIMIT 10` shapes and `events` 43.

## E35: the other engines and formats on the final tree (NVMe, `e35-*`)

Not a tuning experiment: where the final tree stands among the readers a user could pick
instead. Three iterations each, NVMe, same machine and data as everything above. Ratios are to
**DataFusion on Vortex with scan V1** (the acceptance reference), geomean of the minimum.

| Suite | DF + Vortex V2 | DF + Parquet | DF + Lance | DuckDB + Vortex V1 | DuckDB + Vortex V2 | DuckDB + Parquet | DuckDB native |
| ----- | -------------- | ------------ | ---------- | ------------------ | ------------------ | ---------------- | ------------- |
| StatPopGen SF 100 | 0.99 | 2.12 | 3.81 (5 of 11) | 3.29 | 2.62 | 12.05 | 21.89 |
| PolarSignals SF 1 | 0.82 | 5.56 | 3.41 | n/a | n/a | n/a | n/a |
| Nested TPC-H SF 10 | 0.90 | 1.70 | not run | 0.99 | 0.91 | 1.67 | no database |
| listbench: everything | 0.91 | 5.92 | 9.38 | 3.30 | 2.97 | 9.52 | 3.69 |
| listbench: 1% range | 0.81 | 13.93 | 9.21 | 1.69 | 1.92 | 13.18 | 2.72 |
| listbench: one row | 0.70 | 6.98 | 7.09 | 0.97 | 1.19 | 20.36 | 1.41 |
| listbench: filter 1% | 0.69 | 12.27 | 3.60 | 1.60 | 1.15 | 14.92 | 2.40 |
| listbench: filter 50% | 0.79 | 8.61 | 13.62 | 1.72 | 1.55 | 11.04 | 2.33 |
| listbench: limit 10 | 1.09 | 0.87 | 0.59 | 4.48 | 3.27 | 19.96 | 2.03 |

Notes on the table:

- Lance is the E0 run (`e0-*-df-lance.jsonl`, same data and machine, older binary);
  `lance-bench` registers neither `list_sum` nor lambdas, so its StatPopGen geomean covers five
  queries and its listbench shapes exclude the `LIST_SUM` ones. PolarSignals has no DuckDB
  column because its SQL uses `arrow_cast`. Nested TPC-H has no prepared native DuckDB database.
- The DuckDB columns of listbench are the 54 queries of shapes 0, 1, 2, 3, 5 and 9, run one
  query a process under a 40 GB cap (below).
- **V2 with the list layout is the fastest reader of every suite and shape except `LIMIT 10`.**
  On DuckDB the V2 scan needed no change to read list layouts and is ahead of V1 on StatPopGen
  (0.80 of V1) and nested TPC-H (0.92), behind on listbench's range and single-row reads
  (1.14, 1.23).
- `LIMIT 10` is the one shape where another reader wins: these are 1 ms queries (Vortex V1
  1.0, V2 1.0-1.2, Parquet 0.8, Lance 0.6-0.7 ms on the plain tables). The wide nested tables
  are where V2 gives ground to V1: `structs` 2.8 to 3.9 ms, `events` 3.0 to 3.9 ms, against
  Lance's 1.1-1.2 ms. Next to profile.
- PolarSignals q03 (`labels.comm ~ '^comm_0$'`) is the one query of the two acceptance suites
  where another format wins (Lance 0.60 of V1): the regex is not pushed into the Vortex scan
  (E0), so lists are read for rows it then discards. Not a list layout matter; V1 and V2 pay
  the same.

### DuckDB on Vortex cannot read all of `structs` in 40 GB, on either scan

The first E35 run ended when the kernel's OOM killer took `duckdb-bench` at 62 GB resident (and
the session with it); the rerun caps every process at 40 GB with `systemd-run --user --scope -p
MemoryMax=40G`. Under the cap one query fails, on **both** scans: listbench q400, the full
scan of `structs` (`list<struct>`), killed at 41.8 GB. DataFusion runs the same query on the
same file in 366 ms, DuckDB on Parquet in 2.0 s and native DuckDB in 1.3 s. So it is the
DuckDB integration's export of `list<struct>`, it predates this branch (V1 does the same), and
it is not a property of the list layout or of scan V2. Logged for whoever owns `vortex-duckdb`;
not investigated further here.

## E36: what each mechanism buys (`d68223210`, `e36-*`)

The final tree with one mechanism switched off at a time, against V1 with the list layout.
NVMe one run (5, 5 and 3 iterations); S3 two rounds pooled (5, 4, 3 iterations each). listbench
is the 54 queries of shapes 0, 1, 2, 3, 5 and 9. Ratios to V1 are geomeans of the minimum;
single S3 queries move 10-15% between rounds, suite geomeans about 3%.

| Off | Setting | PolarSignals NVMe | PolarSignals S3 | StatPopGen NVMe | StatPopGen S3 |
| --- | ------- | ----------------- | --------------- | --------------- | ------------- |
| nothing | | 0.82 | 0.81 | 1.01 | 0.78 |
| element index | `VORTEX_LIST_INDEX=off` | 0.83 | 0.79 | 1.02 | **0.95** |
| narrowing one run | `VORTEX_LIST_INDEX_EXACT=1` | 0.82 | 0.81 | 1.01 | 0.78 |
| sizing by values | `VORTEX_SCAN_WEIGH=off` | **1.05** | **0.91** | 1.00 | 0.81 |
| chunks sharing a slot | `VORTEX_SCAN_WEIGH=noshare` | 0.82 | 0.80 | 1.01 | **0.88** |
| partition grid | `VORTEX_PARTITION_CELLS=0` | 0.82 | 0.80 | **1.11** | 0.81 |

| Off | everything | 1% range | one row | filter 1% | filter 50% | limit 10 |
| --- | ---------- | -------- | ------- | --------- | ---------- | -------- |
| **listbench NVMe** | | | | | | |
| nothing | 0.96 | 0.83 | 0.74 | 0.68 | 0.80 | 1.09 |
| element index | 0.93 | 0.87 | 0.74 | 0.65 | 0.79 | 1.07 |
| narrowing one run | 0.95 | 0.84 | 0.76 | 0.68 | 0.80 | **1.41** |
| sizing by values | 1.00 | **1.34** | 0.73 | 0.71 | 0.82 | 1.04 |
| chunks sharing a slot | 0.95 | 0.84 | 0.72 | 0.70 | 0.83 | 1.10 |
| partition grid | 0.95 | 0.85 | 0.74 | 0.69 | 0.81 | 1.06 |
| **listbench S3** | | | | | | |
| nothing | 0.90 | 0.78 | 0.69 | 0.69 | 0.77 | 0.49 |
| element index | **1.05** | **1.01** | **0.92** | **0.86** | **0.96** | **0.99** |
| narrowing one run | 0.89 | 0.78 | 0.72 | 0.73 | 0.76 | 0.59 |
| sizing by values | **1.15** | 0.87 | 0.68 | 0.79 | 0.90 | 0.50 |
| chunks sharing a slot | **1.44** | 0.77 | 0.69 | **0.90** | **0.97** | 0.48 |
| partition grid | 0.90 | 0.75 | 0.69 | 0.70 | 0.76 | 0.50 |

What each one is for:

- **Element index: S3.** It does nothing on NVMe, where a round costs nothing, and on S3 it is
  the difference between beating V1 and matching it on StatPopGen (0.78 against 0.95) and on
  every shape of listbench. PolarSignals is level in the geomean because it splits: the queries
  that read lengths or a few lists lose without the index (q02 0.63 to 0.80, q10 0.44 to 0.51,
  q11 0.45 to 0.56), while the three heaviest reads came out faster without it in these two rounds (q03 0.97 to
  0.76, q08 1.14 to 0.78, q01 1.04 to 0.81 by minimum and level by median). **That did not
  reproduce** in a traced rerun of q08 (below: level, and noisier without the index), so
  it is noise, not a finding.
- **Narrowing a single run: `LIMIT 10` only** (1.09 to 1.41 on NVMe, 0.49 to 0.59 on S3), and
  nothing anywhere else.
- **Sizing by values: PolarSignals** (q00 0.66 to 3.37 on NVMe without it, q01/q03/q08 1.4 to
  1.9) and range reads on NVMe; on S3 it is also what keeps light rows moving.
- **Chunks sharing a slot: S3 full scans and filters** (StatPopGen 0.78 to 0.88, listbench
  everything 0.90 to 1.44). Nothing on NVMe.
- **Partition grid: StatPopGen's two aggregations over everything**, q09 and q10 (0.94 to 1.41
  and 1.03 to 1.78 on NVMe, q10 0.94 to 1.45 on S3). Nothing elsewhere.

Every mechanism is the only thing standing between some shape and a loss to V1, none overlaps
another, and none costs anything where it does not help. Nothing to drop.

One thing the table shows that E32 only guessed at. `structs` on S3 is *ahead* of V1 with
upstream's chunks (full scan 0.94, filter 50% 0.96) and behind with this branch's (1.40, 1.14):
upstream cuts it into chunks of 65,536 rows, one to a slot; this branch into two chunks of
32,768 that share a slot. The same rows are in flight either way, but each chunk states its own
reads, so the stock coalescer builds requests half the size, and with every connection busy
(E32) that is what costs. It is the mirror of PolarSignals q01/q08 above, and both are the
coalescer sizing requests without regard to whether connections are idle or busy. Not this
branch's to change.

### Why a larger request can be slower here, and how far to trust it (`tr-q08-*`)

Owner's objection: a bigger request should beat many small ones, because each request pays a
fixed latency. Checked against the simulator's model and a GET trace of PolarSignals q08.

What the profile charges (`vortex-bench/src/s3/model.rs`): a sample is drawn from the band for
the request's size and the in-flight count, its header and first-byte times are charged as
they are, and its transfer time is scaled linearly by bytes. Headers are 15-20 ms for requests
up to 1 MiB and 20-30 ms in the largest band; the largest band is 768 observations, **all of
exactly 8 MiB** (the probe's requests), at 55-65 ms of transfer, about 135 MB/s. Every request
over 1 MiB is priced from those: about 25 ms + bytes at 135 MB/s. So 1 MiB is about 33 ms,
4 MiB 55 ms, 16 MiB 150 ms. The fixed cost equals the transfer at 3-4 MiB.

The trace, six iterations each (query ms; GETs and MB an iteration; where the bytes are):

| | Query, min-max | GETs | MB | Requests of 8 MiB or more | Their cost, median / max | Last GET starts | IO span |
| - | -------------- | ---- | --- | ------------------------ | ------------------------ | --------------- | ------- |
| V1 | 355-485 | 200 | 347 | 5 a query, 49 MB | 125 / 208 ms | 150 ms in | 259-381 ms |
| V2 | 416-538 | 113 | 352 | 15 a query, 200 MB | 152 / 393 ms | 65-105 ms in | 339-457 ms |
| V2, no index | 359-804 | 478 | 363 | 1 a query, 12 MB | 104 / 225 ms | 190-200 ms in | 292-763 ms |

So the objection holds for what it is about: V2 has fewer rounds and its last request starts
50-80 ms before V1's. What costs is that a request is carried by one connection: V2 states a
chunk's bytes at once, the coalescer finds more neighbours and builds 16 MiB requests, and a
query waits for its slowest request, 150-390 ms, while V1's are 40-70 ms each on connections
that were idle anyway. Merging sixteen 1 MiB neighbours saves fifteen requests and no time
unless they would have queued for a connection (`structs`, where larger is better) or run in
sequence.

How far to trust it:

- Everything over 8 MiB is a linear extrapolation from one probe size. Real connections may
  well carry a larger request faster per byte.
- The model has no shared bandwidth: each connection gets its 135 MB/s whatever else is in
  flight. These runs average about 1 GB/s, under this instance's 15 Gbit/s, but a burst is not.
- **E36's "faster without the index" on PolarSignals q03/q08 does not reproduce**: here q08
  without the index is 1.01 by minimum and 1.13 by median, the same as with it (1.17, 1.11),
  and far noisier. Two rounds of five iterations were not enough to call it; struck from the
  conclusions above.
- The gap this is about is 10-17% of one query, about 60 ms.

AWS's own guidance for parallel ranged GETs is 8-16 MB parts, which is the stock cap. Nothing
here is evidence strong enough to argue with the default.

### Real S3 says the simulator is wrong about request size (`s3-real-*`)

Owner: "what do you think? do some research maybe on object store coalescing."

**What other readers do** (sources read, not recalled):

| Reader | Merges ranges within | Largest request | In flight |
| ------ | -------------------- | --------------- | --------- |
| Vortex | 1 MiB | 16 MiB | per scan |
| Arrow C++ `ReadRangeCache` | 8 KiB | 32 MiB | |
| Rust `object_store::coalesce_ranges` (arrow-rs Parquet, DataFusion) | 1 MiB | none | 10 |
| Lance | 64 KiB | 16 MiB, larger reads are split | 64 |
| DuckDB Parquet | 16 KiB between columns | a column chunk; 1 MB prefetch | |
| AWS guidance | | 8-16 MB ranges, one connection per 85-90 MB/s wanted | |

Arrow derives both numbers from two measurements (`CacheOptions::MakeFromNetworkMetrics`): the
gap worth reading through is first-byte time x bandwidth, and a request should be large enough
to spend 90% of its time transferring, "but we also want to leverage parallelism by slicing
very large IO chunks". Lance bridges gaps only when requests already queue behind its
connections, and caps what that builds at 1 MiB "so coalescing never creates multi-megabyte
tail-latency stragglers on a single connection". AnyBlob (Durner, Leis, Neumann, VLDB 2023)
finds 8-16 MiB the cost-throughput optimum once bandwidth is saturated. `driver.rs` already
carries a FIXME to separate the merge distance from the maximum read.

**Measured here** (`s3_request_size.py`, `s3_request_size_warm.py`): anonymous ranged GETs of a
public 172 GB object in `us-east-1` from this instance, one process a kept-alive connection,
each warmed just before it is timed. About 50 GB read in all.

One request, alone:

| | First byte | Then |
| - | ---------- | ---- |
| A range S3 served in the last seconds | 25 ms (p90 35), also with 64 in flight | 100 MiB/s: 16 MiB 148 ms, 32 MiB 317 ms, 64 MiB 652 ms, to the millisecond |
| A range not read before | 160-200 ms | the same |

A read cut into requests sent at once, wall ms, median of the warm repetitions (minimum):

| Request size | 64 MiB read | 352 MiB read |
| ------------ | ----------- | ------------ |
| 1 MiB | 263 (69) | 345 (336) |
| 2 MiB | 140 (76) | 316 (305) |
| 4 MiB | 80 (67) | 265 (250) |
| 8 MiB | 107 (88) | 244 (236) |
| 16 MiB | 172 (171) | 274 (252) |
| 32 MiB | 339 (338) | |
| 64 MiB | 674 (673) | |
| two rounds of 2 MiB, the second after the first | 116 (96) | 523 (392) |

On ranges not read before (352 MiB, six repetitions, fresh ranges each): 1 MiB 583, 2 MiB 465,
4 MiB 576, 8 MiB 494, 16 MiB 651, two rounds 783.

What it says:

- **A connection is capped near 100 MiB/s**, as AWS says. So the simulator's 135 MB/s is
  about right, and for a small read the effect E19-E22 saw is real: 64 MiB as four 16 MiB
  requests takes 172 ms, as sixteen 4 MiB requests 80 ms.
- **The instance is capped too, near 1.2-1.5 GB/s, and the simulator has no such cap.** A
  352 MiB read takes 245-275 ms whether it is cut at 4, 8 or 16 MiB. The simulator gives
  every connection its own 135 MB/s, so there 190 requests of 2 MiB finish in 40 ms; here
  they take 316. PolarSignals q08 reads 350 MB a query, so its "requests too large" gap
  (and q01's, and nested TPC-H's) is the simulator's, not S3's.
- **Small requests lose to the tail.** A read waits for its slowest request and more requests
  draw a slower one: 1 MiB pieces are the worst cut at both sizes, and vary fourfold between
  repetitions. **The 2 MiB cap of E20-E22 would have been a regression on real S3** (140
  against 107 ms, 316 against 244). The owner's objection was right.
- **A second round costs what the owner said it would**: 523 against 244-274 ms at 352 MiB,
  and on bytes S3 has not served lately each round adds 160-200 ms of first byte before
  anything else. The simulator only ever sees warm ranges (its probe rereads four 16 MiB
  fixtures; benchmark iterations reread a file), at 17-25 ms.
- **8 MiB is at least as good as 16 MiB in both columns**, and 4-8 MiB is where the small
  read is fastest. If the stock cap moved at all it would be to 8 MiB, which is still AWS's
  range; one instance and one object are not enough to ask for that.

What this does to the results above:

- Conclusions that rest on **rounds** stand and are understated: the element index, lengths
  from offsets, reading ahead.
- Conclusions that rest on **request size on S3** do not: "V2's requests are too large" (E26,
  E32, E34, E36), and everything E12 and E19-E22 measured about caps. `structs` on S3, where
  two chunks sharing a slot halve the requests, is the one place the simulator and S3 agree
  on the direction (larger is better), and it is this branch's own doing.
- The simulator's model lacks a shared bandwidth limit, sizes over 8 MiB, more than 64 in
  flight, and cold ranges. For its owner.

Sources: [AWS S3 performance guidelines](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-guidelines.html),
[AnyBlob, PVLDB 16(11)](https://vldb.org/pvldb/vol16/p2769-durner.pdf),
[Arrow `caching.cc`](https://github.com/apache/arrow/blob/main/cpp/src/arrow/io/caching.cc),
[`object_store` `util.rs`](https://github.com/apache/arrow-rs-object-store/blob/main/src/util.rs),
[Lance `scheduler.rs`](https://github.com/lance-format/lance/blob/main/rust/lance-io/src/scheduler.rs),
[DuckDB `thrift_tools.hpp`](https://github.com/duckdb/duckdb/blob/main/extension/parquet/include/thrift_tools.hpp).

## E37: the simulator with shared bandwidth, and the S3 comparisons again (`3dca2390f`)

Two optional limits in `vortex-bench/src/s3/server.rs`, both off unless set:

- `S3_SIMULATE_BANDWIDTH_MIB`: MiB a second that all responses share, first come first served
  by 16 KiB frame; a frame the limit delays delays the rest of its response by as much. With it
  on, a request's own cost is drawn from the profile's uncontended samples, because the
  profile's costs by in-flight count are its approximation of the same thing.
- `S3_SIMULATE_STEADY_MIB`: MiB a second a response gets beyond the largest size the profile
  observed (8 MiB), in place of extrapolating the first 8 MiB's rate.

Set to this instance's 15 Gbit/s (1788) and the 95 MiB/s measured above, and the experiment
of the previous section replayed against the simulator (`sim-*.tsv`, wall ms, median):

| Read, request size | Real S3 | Stock | With limits |
| ------------------ | ------- | ----- | ----------- |
| 64 MiB, 1 MiB | 263 | 85 | 124 |
| 64 MiB, 2 MiB | 140 | 79 | 74 |
| 64 MiB, 4 MiB | 80 | 93 | 88 |
| 64 MiB, 8 MiB | 107 | 111 | 95 |
| 64 MiB, 16 MiB | 172 | 164 | 180 |
| 64 MiB, 32 MiB | 339 | 286 | 343 |
| 64 MiB, 64 MiB | 674 | 534 | 678 |
| 64 MiB, two rounds of 2 MiB | 116 | 104 | 124 |
| 352 MiB, 1 MiB | 345 | 279 | 372 |
| 352 MiB, 2 MiB | 316 | 101 | 220 |
| 352 MiB, 4 MiB | 265 | 128 | 252 |
| 352 MiB, 8 MiB | 244 | 207 | 255 |
| 352 MiB, 16 MiB | 274 | 301 | 314 |
| 352 MiB, two rounds of 2 MiB | 523 | 174 | 261 |

Stock, a 352 MiB read is three times faster in 2 MiB requests than in 16 MiB ones; on S3 they
are level. With the limits the cuts from 4 to 16 MiB are within 15% of S3. Still wrong, both
in V1's favour: many small requests have no tail (2 MiB: 220 against 316; 1 MiB of a small
read: 124 against 263), and a second round costs half of what it does (261 against 523).
(A first version slept on a timer for every frame and capped each response at 16 MiB/s; the
table is from the fixed one, and with both variables unset the pacing is the stock code path.)

The S3 comparisons with the limits on, three rounds pooled (5, 4, 3 iterations), ratio to V1
with the list layout, minimum and median (`e37-*`):

| Suite | V2 | no index | upstream sizing | no slot sharing | 4M-value chunks, no sharing |
| ----- | -- | -------- | --------------- | --------------- | --------------------------- |
| PolarSignals | 0.82, 0.85 | 0.86, 0.94 | 0.85, 0.90 | 0.82, 0.84 | 0.83, 0.83 |
| StatPopGen | 0.75, 0.78 | 0.93, 0.94 | 0.80, 0.82 | 0.84, 1.03 | 0.76, 0.80 |
| listbench, everything | 0.89, 0.88 | 0.95, 0.99 | 1.02, 1.00 | 1.07, 1.08 | 0.89, 0.87 |
| listbench, 1% range | 0.71, 0.72 | 0.92, 0.91 | 0.84, 0.75 | 0.76, 0.72 | 0.72, 0.69 |
| listbench, one row | 0.71, 0.67 | 0.98, 0.93 | 0.71, 0.68 | 0.71, 0.69 | 0.71, 0.67 |
| listbench, filter 1% | 0.77, 0.80 | 0.78, 0.85 | 0.86, 0.88 | 0.91, 0.95 | 0.78, 0.81 |
| listbench, filter 50% | 0.87, 0.88 | 0.91, 0.94 | 0.95, 0.95 | 1.02, 1.04 | 0.89, 0.88 |
| listbench, limit 10 | 0.54, 0.59 | 0.99, 0.97 | 0.55, 0.57 | 0.56, 0.60 | 0.55, 0.56 |
| Nested TPC-H | 0.96, 0.97 | | | | |

- **The suite results hold**, a little better than on the stock simulator: PolarSignals 0.81
  to 0.82, StatPopGen 0.78 to 0.75, nested TPC-H 1.03 to 0.96, listbench everything 0.90 to
  0.89.
- **The gaps that were request size are gone**: PolarSignals q01 1.01, 0.99 and q08 1.00, 1.00
  (were 1.04-1.17); nested TPC-H q12 0.97 and q13 1.01 by minimum (were 1.3); `structs` full
  scan 1.06 (was 1.40) and filter 50% 1.05. A 6.3 GB scan is now 3.6 s on either engine: it
  is the instance's bandwidth.
- **Every mechanism still earns its place on S3**: the index (StatPopGen 0.75 to 0.93, a
  single row 0.71 to 0.98, `LIMIT 10` 0.54 to 0.99), sizing by values (PolarSignals q00 1.40,
  q01 1.25, q08 1.20 without it; `sparse` 1.82), slot sharing (StatPopGen median 0.78 to 1.03,
  `sparse` 1.88, `structs` 1.28).
- **2M-value chunks that share a slot equal 4M-value chunks on S3** in every row, so the
  smaller chunk costs nothing there and keeps what it wins on NVMe (E24).
- **What is left on the acceptance suites on S3 is PolarSignals q05** (1.43, 1.32): the
  predicate round (E24), in a query that reads no list. StatPopGen has no query behind V1.

### `LIMIT 10` on the wide nested tables: the plan for the whole file (NVMe)

`SELECT v LIMIT 10` on `structs` (one 6.3 GB file at SF 10), 300 iterations, min and median ms:

| | V1, list | V2, list | V1, flat | V2, flat |
| - | -------- | -------- | -------- | -------- |
| `structs` SF 10 | 2.5, 3.2 | 3.3, 4.6 | 3.2, 4.1 | 2.8, 3.4 |
| `events` SF 10 | 2.8, 3.8 | 3.2, 5.4 | 3.5, 4.4 | 3.4, 4.4 |
| `structs` SF 1 | 1.9, 3.1 | 2.1, 3.9 | | |

V2's time grows with the file (2.1 to 3.3 ms for ten times the rows; V1's 1.9 to 2.5), and
with the list layout more than without. Profiles of 1,500 iterations of each scan (190 and 256
billion cycles): what V2 has and V1 does not is lowering the file's layout to a plan and
dropping it again (`Concat::map_chunks`, `LazyPlan`, `slots_from_layout_slots`: 13 billion),
`VortexFile::scan_file` copying segment locations (5), the allocator (8), and kernel time that
does not resolve to symbols (32). `ListPack`'s own code is 1 billion. So the cost is the
engine building a plan node for every chunk of every leaf on each query, of which a list
layout has more (elements, offsets and validity at every level); the plan cache that would
keep it is held weakly and gone between queries. With each mechanism off in turn (60
iterations) nothing moves it outside the noise of a 3 ms query. The engine's, not the list's.

## E38: fewer cores, and peak memory (2026-12-16, `5ca973712`)

Every sizing constant was tuned on this 32-core box, and memory had not been measured.
`bench.sh` now takes `CORES=<n>` (the benchmark is confined with `taskset`, the simulator is
not) and reports the peak resident memory of the benchmark process. One run each; S3 is the
simulator with shared bandwidth (E37). `noshare` is `VORTEX_SCAN_WEIGH=noshare`, `woff` is
upstream's chunk sizing (`VORTEX_SCAN_WEIGH=off`). listbench is shapes 0, 3 and 5 of the nine
tables. Ratio to V1 with the list layout at the same core count, minimum and median (`e38-*`).

| NVMe cores | Suite | V2 | noshare | woff |
| ---------- | ----- | -- | ------- | ---- |
| 32 | PolarSignals | 0.81, 0.80 | 0.81, 0.80 | 1.03, 1.02 |
| 32 | StatPopGen | 1.00, 0.96 | 0.99, 0.96 | 0.98, 0.96 |
| 32 | everything | 0.93, 0.91 | 0.92, 0.91 | 1.00, 0.98 |
| 16 | PolarSignals | 0.92, 0.91 | 0.93, 0.92 | 1.24, 1.22 |
| 16 | StatPopGen | 1.00, 0.99 | 1.00, 0.97 | 1.00, 0.97 |
| 16 | everything | 0.87, 0.87 | 0.89, 0.89 | 0.91, 0.92 |
| 8 | PolarSignals | 0.97, 0.97 | 0.98, 0.97 | 1.31, 1.30 |
| 8 | StatPopGen | 1.00, 0.99 | 0.99, 0.99 | 0.98, 0.97 |
| 8 | everything | 0.84, 0.83 | 0.88, 0.88 | 0.88, 0.88 |
| 4 | PolarSignals | 0.97, 0.96 | 0.97, 0.97 | 1.13, 1.12 |
| 4 | StatPopGen | 1.01, 1.00 | 1.01, 1.00 | 0.99, 0.99 |
| 4 | everything | 0.81, 0.81 | 0.85, 0.85 | 0.82, 0.83 |

| S3 cores | Suite | V2 | noshare | woff |
| -------- | ----- | -- | ------- | ---- |
| 32 | PolarSignals | 0.81, 0.86 | 0.81, 0.84 | 0.85, 0.92 |
| 32 | StatPopGen | 0.77, 0.78 | 0.90, 0.99 | 0.83, 0.81 |
| 32 | everything | 0.87, 0.84 | 1.06, 1.09 | 1.04, 1.04 |
| 32 | filter 50% | 0.86, 0.87 | 0.99, 1.06 | 0.92, 0.95 |
| 16 | PolarSignals | 0.79, 0.82 | 0.81, 0.88 | 0.94, 1.00 |
| 16 | StatPopGen | **0.99, 1.01** | 1.10, 1.16 | 0.85, 0.83 |
| 16 | everything | 0.83, 0.84 | 1.12, 1.18 | 1.01, 1.03 |
| 16 | filter 50% | 0.85, 0.82 | 1.10, 1.11 | 0.96, 0.95 |
| 8 | PolarSignals | 0.82, 0.82 | 0.83, 0.89 | 0.96, 0.97 |
| 8 | StatPopGen | **0.91, 1.02** | 1.04, 1.12 | 0.84, 0.84 |
| 8 | everything | 0.69, 0.72 | 1.09, 1.05 | 0.93, 0.90 |
| 8 | filter 50% | 0.68, 0.67 | 1.00, 1.04 | 0.78, 0.77 |
| 4 | PolarSignals | 0.86, 0.89 | 0.92, 0.88 | 0.98, 0.95 |
| 4 | StatPopGen | **0.99, 0.99** | 1.09, 1.11 | 0.89, 0.89 |
| 4 | everything | 0.40, 0.40 | 0.75, 0.75 | 0.60, 0.61 |
| 4 | filter 50% | 0.36, 0.36 | 0.65, 0.66 | 0.46, 0.45 |

Peak resident memory, GB:

| Suite, storage, cores | V1 | V2 | noshare | woff |
| --------------------- | -- | -- | ------- | ---- |
| PolarSignals, NVMe, 32 | 4.0 | 3.3 | 3.3 | 5.6 |
| StatPopGen, NVMe, 32 | 9.6 | 7.6 | 7.4 | 12.9 |
| listbench, NVMe, 32 | 26.4 | 27.7 | 27.4 | 30.7 |
| StatPopGen, NVMe, 8 | 6.8 | 5.4 | 5.2 | 12.5 |
| StatPopGen, S3, 32 | 9.9 | 8.0 | 7.3 | 12.9 |
| listbench, S3, 8 | 24.6 | 25.3 | 25.2 | 26.1 |

- **NVMe holds at every core count**: V2 is never behind V1 from 32 cores down to 4, and
  sizing by values matters more with fewer cores (PolarSignals with upstream's chunks 1.24 at
  16 cores, 1.31 at 8).
- **Memory is level with V1 or below it**, and well below upstream's sizing on the heavy rows
  (StatPopGen 7.6 GB against 12.9).
- **On S3 the synthetic suite gains as cores fall** (full scans 0.87 at 32 cores, 0.40 at 4):
  V1's reads in flight follow its cores more closely than V2's.
- **StatPopGen on S3 loses its lead below 32 cores**: 0.77 at 32, level with V1 at 16, 8 and
  4, where upstream's two whole-table chunks are at 0.84-0.89. What a scan has in flight is
  the driver's slots, `4 * cores`, times what a slot carries, and `SLOT_VALUES` was chosen at
  128 slots. So the slot's size is a 32-core constant. Slot sharing matters at every count
  (`noshare` 1.04-1.16). E38b sweeps `SLOT_VALUES` at 16 and 8 cores.

(The run of StatPopGen on S3 at 4 cores logged a failure after it had written its results: I
edited `bench.sh` while it ran. Its numbers are in the table.)

## E39: the index spaced by element bytes, against the old index, no index and #12435 (2026-12-16, `27c3869a3`)

The file writer cuts a column into chunks by bytes (1 MiB uncompressed, a multiple of 8,192
rows), and the index was spaced by elements: 65,536 of them are 1/16 of a chunk of `int8`,
half a chunk of `int64`, 8 chunks of 400-byte strings, and 64 MB of leaf data when an element
is a vector of 256 floats. `27c3869a3` spaces the anchors by uncompressed element bytes, 1 MiB,
greedily (a list is anchored once the elements since the last anchor weigh a spacing), with no
cap. Same wire format, same reader.

Two tables were added for the case (`34ae1d545`): `docs` (`list<utf8>`, about 8 passages of
100-700 bytes, queries 9xx) and `multi_vec` (`list<list<f32>>`, about 6 vectors of 256 floats,
queries 10xx).

Configurations: `old` the 65,536-element index, `noindex` the same files read with
`VORTEX_LIST_INDEX=off`, `rk` the head of #12435 (`origin/rk/scan-v2-list-layout`, 43 commits
of `develop` newer than this branch's base, built in a worktree with this branch's benchmark
code) on the `old` files, whose index it ignores, `new` the byte-spaced index, `new-x` the same
without narrowing (`VORTEX_LIST_INDEX_EXACT`). (A sixth, spaced by the heaviest column of a
struct, came out identical to `new`: the weighting was a no-op, fixed after this run.) Files
are read twice before every NVMe run and only the benchmark process is under the memory cap:
the first attempt read freshly written files under the cap and every iteration was cold.

Ratio to V1 with the list layout, minimum and median. NVMe is one run (`e39-*`), S3 two runs
pooled (`e39-r1-*`, `e39-r2-*`), on the simulator with shared bandwidth.

| NVMe | old | noindex | rk | new | new-x |
| ---- | --- | ------- | -- | --- | ----- |
| PolarSignals | 0.81 | 0.81 | 0.82 | 0.79 | 0.80 |
| StatPopGen | 0.99 | 0.98 | 0.96 | 0.98 | 0.98 |
| everything | 0.95 | 0.94 | 1.02 | 0.95 | 0.95 |
| 1% range | 0.87 | 0.88 | **0.72** | 0.85 | 0.86 |
| one row | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 |
| filter 1% | 0.77 | 0.64 | 0.70 | 0.68 | 0.69 |
| filter 50% | 0.86 | 0.84 | 0.95 | 0.84 | 0.86 |
| `LIMIT 10` | 1.14 | 1.07 | 1.06 | 1.15 | 1.22 |

| S3 | old | noindex | rk | new | new-x |
| -- | --- | ------- | -- | --- | ----- |
| PolarSignals | 0.82, 0.83 | 0.84, 0.92 | 0.83, 0.88 | 0.81, 0.84 | 0.80, 0.85 |
| StatPopGen | 0.75, 0.76 | 0.93, 0.95 | 0.96, 0.96 | 0.75, 0.77 | 0.76, 0.76 |
| everything | 0.94, 0.91 | 1.00, 1.03 | 1.21, 1.18 | 0.93, 0.89 | 0.91, 0.87 |
| 1% range | 0.73, 0.72 | 0.89, 0.90 | 0.89, 0.86 | 0.74, 0.70 | 0.74, 0.69 |
| one row | 0.72, 0.72 | 0.96, 0.98 | 0.95, 0.98 | 0.70, 0.70 | 0.71, 0.69 |
| filter 1% | 0.84, 0.87 | 0.73, 0.79 | 0.92, 0.99 | 0.77, 0.78 | 0.76, 0.81 |
| filter 50% | 0.90, 0.93 | 0.95, 0.95 | 1.21, 1.19 | 0.89, 0.89 | 0.91, 0.91 |
| `LIMIT 10` | 0.55, 0.58 | 0.98, 0.97 | 0.97, 0.98 | 0.53, 0.59 | 0.59, 0.60 |

Single queries the suite numbers hide (S3, minimum):

| Query | old | noindex | rk | new | new-x |
| ----- | --- | ------- | -- | --- | ----- |
| `multi_vec` filter 1% (q1003) | **1.26** | 0.38 | 0.35 | 0.43 | 0.42 |
| `multi_vec` `LIMIT 10` (q1009) | 0.65 | 0.95 | 0.92 | 0.37 | 0.47 |
| `docs` filter 1% (q903) | 1.09 | 0.76 | 0.74 | 0.92 | 0.94 |
| `heavy_tail` filter 1% (q203) | 0.60 | 0.45 | 0.46 | 0.67 | 0.68 |
| `heavy_tail` `LIMIT 10` (q209) | 0.58 | 1.06 | 1.15 | 0.77 | 0.87 |
| `events` `LIMIT 10` (q809) | 0.70 | 1.06 | 1.05 | 0.62 | 0.91 |
| `deep` filter 1% (q703) | 0.64 | 0.76 | 1.48 | 0.64 | 0.66 |
| StatPopGen q07, q08 | 0.56 | 0.76, 0.83 | 0.94, 0.95 | 0.56, 0.57 | 0.55, 0.56 |

Layout flatbuffer bytes (`vx inspect`): no index / old / new.

| File | no index | old | new |
| ---- | -------- | --- | --- |
| `short` | 246,760 | 263,944 | 281,136 |
| `fixed_long` | 55,936 | 71,568 | 71,816 |
| `structs` | 477,992 | 511,136 | 659,592 |
| `deep` | 71,808 | 98,952 | 108,080 |
| `docs` | - | 55,352 | 78,216 |
| `multi_vec` | - | 131,696 | 101,976 |
| PolarSignals | 62.1K | 70,360 | 107,816 |
| StatPopGen | 1,014K | 1,052,352 | 1,140,928 |

- **Any index beats none and beats #12435 on S3**: StatPopGen 0.75 against 0.93 and 0.96, one
  row 0.70 against 0.96, `LIMIT 10` 0.53 against 0.98. #12435 pays a round per list level
  (`deep` filter 1.48, `events` and `structs` full scans) and has no slot sharing (full scans
  1.21, filter 50% 1.21).
- **On NVMe the three designs are level on the acceptance suites.** #12435 is ahead on 1%
  ranges (0.72 against 0.85): it cuts chunks four times smaller. It is behind on full scans
  and half-selective filters for the same reason. E41 takes the win without the loss.
- **The byte-spaced index fixes heavy elements**: `multi_vec` filter 1.26 to 0.43 on S3 and
  1.47 to 0.66 on NVMe. On the acceptance suites it equals the old one.
- **It is worse than the old one where the old one happened to fit**: `heavy_tail` (`int64`
  elements, 131,072 to a chunk). The old anchors sat on multiples of 65,536 elements, which
  are chunk boundaries, so a read between two anchors was one chunk. Greedy byte spacing puts
  an anchor every one to two chunks' worth, nowhere in particular, so the same read is two or
  three chunks. The same shows against `noindex` on scattered filters (q203 0.67 against 0.45,
  q903 0.92 against 0.76): reading ahead costs bytes that offsets-first does not read.
- **Narrowing is now worth little except on deep nesting**: `LIMIT 10` 0.53 against 0.59 on
  S3, almost all of it `events` (0.62 against 0.91).
- **The index grew**, because a struct was weighed whole: PolarSignals' layout by 53% over
  the old index. Fixed by weighing the heaviest column (below).

What this says about the index: the bytes a read costs are whole chunks, so what matters is
where the anchors sit relative to chunk boundaries, not only how far apart they are. Every
chunk the writer cuts is a multiple of 8,192 rows, and a column of fixed-width values is cut
at a power of two of rows (`int64` 131,072, `float32` 262,144, dictionary codes 524,288,
400-byte strings 8,192). E42 puts the anchors on that grid.

## E40: chunks of the string tables cut 16 times smaller (2026-12-16)

`docs` and `strings` were behind V1 on 1% ranges with any index or none (`docs` 1.85 on NVMe).
`c16` is `VORTEX_SCAN_CHUNK_VALUES=131072`. Ratio to V1, minimum (`e40-*`, five iterations).

| Query | NVMe base | NVMe c16 | S3 base | S3 c16 |
| ----- | --------- | -------- | ------- | ------ |
| `strings` everything (q500) | 0.86 | 0.95 | 0.88 | 0.89 |
| `strings` 1% range (q501) | 1.13 | **0.65** | 0.74 | 0.69 |
| `strings` filter 1% (q503) | 0.55 | 0.64 | 0.84 | 0.87 |
| `strings` filter 50% (q505) | 0.70 | 0.78 | 0.83 | 0.98 |
| `docs` everything (q900) | 1.11 | 1.06 | 1.06 | 1.00 |
| `docs` 1% range (q901) | 1.81 | **1.47** | 1.15 | 0.78 |
| `docs` filter 50% (q905) | 1.00 | 1.01 | 0.98 | 0.97 |

Smaller chunks help a small range, which otherwise is one or two chunks on one or two cores,
and cost a tenth on scans that already have a chunk for every core. The same trade as E29
(`share4`) and as #12435. So the chunk size should follow how much of the scan pruning keeps:
E41.

## E38b: what a slot carries, with fewer cores (2026-12-16)

`VORTEX_SCAN_SLOT_VALUES` at 4M (the default), 16M and 64M, on S3 at 16, 8 and 32 cores, and
on NVMe at 32. Ratio to V1 at the same cores, minimum and median (`e38b-*`; listbench is shapes
0, 3 and 5).

| S3 cores | Suite | 4M | 16M | 64M |
| -------- | ----- | -- | --- | --- |
| 32 | PolarSignals | 0.80, 0.84 | 0.80, 0.86 | 0.79, 0.83 |
| 32 | StatPopGen | 0.76, 0.78 | 0.75, 0.78 | 0.75, 0.78 |
| 32 | listbench | 0.84, 0.83 | 0.81, 0.78 | 0.82, 0.80 |
| 16 | PolarSignals | 0.78, 0.85 | 0.79, 0.85 | 0.78, 0.86 |
| 16 | StatPopGen | 0.89, 0.95 | **0.82, 0.82** | 0.81, 0.83 |
| 16 | listbench | 0.82, 0.85 | 0.75, 0.78 | 0.76, 0.77 |
| 8 | PolarSignals | 0.81, 0.81 | 0.80, 0.82 | 0.81, 0.81 |
| 8 | StatPopGen | 0.89, 0.98 | **0.82, 0.83** | 0.82, 0.83 |
| 8 | listbench | 0.66, 0.69 | 0.58, 0.59 | 0.56, 0.57 |

On NVMe at 32 cores the three are the same (PolarSignals 0.82/0.81/0.81, StatPopGen 1.00,
listbench 0.79). Peak memory does not move with the slot (StatPopGen 8.0-8.1 GB at 32 cores,
5.3-5.9 at 8; V1 9.9-10.3 and 6.9).

16M is as good or better in every row and 64M adds nothing, so `SLOT_VALUES` is 16M: eight
2M-value chunks to a slot. StatPopGen at 16 cores per query: q02 1.04 to 0.83, q05 1.44 to
0.84, q09 1.06 to 0.87.

## E41: chunks cut finer when pruning leaves few rows (2026-12-16)

A 1% range was one or two chunks, so one or two cores decoded it (E29, E40, and #12435's lead
in E39). Smaller chunks for every scan cost a tenth on full scans and half-selective filters.
The planner of a scan's chunks is made after zone pruning and knows the rows it kept, so the
chunk size can follow them.

First rule: cut what pruning kept into a chunk for each core, down to a floor of 65,536 leaf
values (`FINE_CHUNK_VALUES`) and 512 rows. `base` is `VORTEX_SCAN_FINE_VALUES=0`. NVMe, ratio to
V1, minimum (`e41-*`):

| | base | first rule |
| - | ---- | ---------- |
| 1% range | 0.86 | **0.63** |
| everything | 0.97 | 0.98 |
| filter 1% | 0.69 | 0.74 |
| filter 50% | 0.85 | **0.92** |
| PolarSignals | 0.82 | 0.84 |
| PolarSignals q01, q03 | 1.01, 1.03 | **1.13, 1.29** |

It cut every filtered scan finer, also one whose filter prunes nothing: an engine splits a
file into a part per core, a part that keeps all its rows has a few chunks, and the rule cut
them into 32. A part cannot see the other parts. What it can see is the share of its own rows
that pruning dropped, and a filter that drops most of one part has usually dropped most of the
others. Second rule (`chunk_rows` in `execution/chunk.rs`): the cores left idle are
`cores * pruned / rows`, and the kept rows are cut into a chunk for each of those. Nothing
pruned, nothing changes. NVMe (`e41b-*`):

| | base | second rule |
| - | ---- | ----------- |
| 1% range | 0.87 | **0.64** |
| everything | 0.95 | 0.94 |
| one row | 0.71 | 0.74 |
| filter 1% | 0.70 | 0.70 |
| filter 50% | 0.83 | 0.84 |
| `LIMIT 10` | 1.15 | 1.16 |
| PolarSignals | 0.82 | 0.81 |
| PolarSignals q01, q03 | 0.97, 0.98 | 0.97, 0.98 |
| StatPopGen | 1.01 | 1.01 |

On S3 (E42, where every V2 configuration has the rule) 1% ranges are 0.64 against 0.73 before.
On NVMe the `docs` 1% range went from 1.79 to 0.99 and the `strings` one from 1.12 to 0.68.

`SLOT_VALUES` is 16M from here on (E38b).

## E42: anchors on the grid chunks are cut on (2026-12-16)

E39 showed that where anchors sit matters as much as how far apart they are. The writer cuts
every column into chunks of a multiple of 8,192 rows, and a column of one width into chunks of
one power of two of rows: `int64` 131,072, `float32` 262,144, dictionary codes 524,288, short
strings 65,536, 400-byte strings 8,192 (read from the layouts of the listbench files).

New rule (`Anchors` in the list writer; same wire format, same reader). The element rows are
laid on a grid of cells, a cell being the power of two of rows whose bytes in the heaviest
column come nearest 1 MiB. At every grid point two lists are anchored: the first to start at
or after it, and the list before that one when it holds the point. Then the elements the
index gives for a run of lists start less than one cell before the run's and end at most one
cell after, where the greedy rule gave one and two spacings, and when chunks start on grid
points they are exactly the chunks that hold the run's elements. The second anchor of a pair
costs two bytes (a list delta of one), and it subsumes the old rule for a list longer than a
spacing. The heaviest column of struct elements is the heaviest field (the weighting that was
a no-op in E39).

`g1m` is the grid at 1 MiB, `g1mx` the same without narrowing, `h1m` E39's greedy spacing,
`g64k` a fixed grid of 65,536 elements. Every V2 configuration has E41's chunk rule and 16M
slots. NVMe one run (`e42-*`), S3 two runs pooled (`e42-r1-*`, `e42-r2-*`), `rk` one. Ratio to
V1 with the list layout, minimum.

| NVMe | old | noindex | rk | h1m | g1m | g1mx |
| ---- | --- | ------- | -- | --- | --- | ---- |
| PolarSignals | 0.80 | 0.81 | 0.82 | 0.80 | 0.79 | 0.80 |
| StatPopGen | 0.99 | 0.99 | 0.97 | 1.00 | 0.99 | 0.99 |
| everything | 0.96 | 0.95 | 1.03 | 1.02 | 0.96 | 0.97 |
| 1% range | 0.65 | 0.63 | 0.72 | 0.63 | 0.65 | 0.64 |
| one row | 0.76 | 0.79 | 0.76 | 0.74 | 0.76 | 0.76 |
| filter 1% | 0.77 | 0.64 | 0.71 | 0.70 | **0.65** | 0.68 |
| filter 50% | 0.83 | 0.81 | 0.93 | 0.82 | 0.82 | 0.84 |
| `LIMIT 10` | 1.15 | 1.09 | 1.04 | 1.13 | 1.13 | 1.11 |

| S3 | old | noindex | rk | h1m | g1m | g1mx |
| -- | --- | ------- | -- | --- | --- | ---- |
| PolarSignals | 0.80 | 0.84 | 0.85 | 0.80 | 0.79 | 0.79 |
| StatPopGen | 0.75 | 0.92 | 0.96 | 0.75 | 0.75 | 0.74 |
| everything | 0.89 | 0.97 | 1.18 | 0.89 | 0.88 | 0.89 |
| 1% range | 0.65 | 0.85 | 0.92 | 0.64 | 0.64 | 0.63 |
| one row | 0.73 | 0.98 | 0.98 | 0.71 | 0.70 | 0.70 |
| filter 1% | 0.82 | 0.72 | 0.96 | 0.75 | **0.69** | 0.70 |
| filter 50% | 0.88 | 0.91 | 1.21 | 0.87 | 0.87 | 0.86 |
| `LIMIT 10` | 0.55 | 0.97 | 1.01 | 0.57 | 0.53 | 0.59 |

Single queries (S3, minimum):

| Query | noindex | h1m | g1m | g1mx |
| ----- | ------- | --- | --- | ---- |
| `heavy_tail` filter 1% (q203) | 0.46 | 0.68 | **0.47** | 0.46 |
| `multi_vec` filter 1% (q1003) | 0.39 | 0.43 | **0.32** | 0.36 |
| `deep` filter 1% (q703) | 0.69 | 0.60 | 0.62 | 0.64 |
| `docs` filter 1% (q903) | 0.75 | 0.93 | 0.90 | 0.89 |
| `events` `LIMIT 10` (q809) | 0.98 | 0.67 | 0.77 | **1.12** |
| `multi_vec` `LIMIT 10` (q1009) | 0.94 | 0.48 | 0.39 | 0.42 |

Layout flatbuffer bytes: no index / old / greedy / grid.

| File | no index | old | h1m | g1m |
| ---- | -------- | --- | --- | --- |
| `short` | 246,760 | 263,944 | 281,136 | 291,192 |
| `fixed_long` | 55,936 | 71,568 | 71,816 | 71,568 |
| `heavy_tail` | 185,560 | 199,760 | 207,296 | 228,920 |
| `structs` | 477,992 | 511,136 | 659,592 | 594,936 |
| `deep` | 71,808 | 98,952 | 108,080 | 104,104 |
| `events` | 120,080 | 154,248 | 178,024 | 160,248 |
| PolarSignals | 62.1K | 70,360 | 107,816 | 84,616 |
| StatPopGen | 1,014K | 1,052,352 | 1,140,928 | 1,097,840 |

- **Reading ahead no longer costs bytes that offsets-first does not read**, where chunks
  start on grid points: `heavy_tail` q203 0.68 to 0.47 against 0.46 without an index, and the
  filter 1% shape is ahead of no index on S3 (0.69 against 0.72) and level on NVMe. With this
  the index is ahead of no index on every shape on S3 and level with it on NVMe.
- **`docs` q903 still reads more than no index**, and it is not the index. The request trace
  (`tr-q903-*`) shows no index reading 985 MB of the 1,603 MB file and the grid 1,255 MB, and
  the 270 MB between them are 274 pieces of one chunk (0.87 MB) each, lying between two
  chunks that are needed. The filter keeps 0.1% of the rows, about one a chunk, so a third of
  the chunks hold none. With an index the reads of a scan chunk are requested together and
  the object store's coalescer, which joins reads less than 1 MiB apart, reads through those
  gaps: there is no gap of one chunk in the grid's trace. Without an index the same reads are
  requested as each list's offsets arrive and are not joined: gaps of one chunk are the
  median. So this is the coalescer doing what it is set to do, on a simulator that charges
  for the bytes.
- **Narrowing is still needed where lists are nested and uneven**: `events` `LIMIT 10` 0.77
  with it, 1.12 without. Its trace: 153 MB a query with narrowing, 198 MB without, 127 MB
  with no index (32 partitions each read their first rows). The grid is laid on the rows of
  the list's own elements, and beneath a second list those do not start on the chunks of the
  column that is cut most. E43 lays the grid on that column's rows.
- **#12435 is not ahead through newer `develop`**: V1 built from its branch is level with V1
  here (PolarSignals 0.99, StatPopGen 0.99), so its lead on StatPopGen q07 and q08 on NVMe
  (0.73 and 0.76 against 0.93 and 0.92) is its own. Both are `SELECT *` of a few rows and take
  140-190 ms. Not yet explained.

## E43: the grid laid on the heaviest column beneath the list, through nested lists (2026-12-16)

E42 laid the grid on the rows of the list's own elements. Under a second list those are inner
lists, and the column that is cut into the most chunks is a leaf beneath them, whose rows the
outer grid knew nothing about: a run of outer lists read whole cells of inner lists, and each
cell of inner lists spread over several chunks of the leaf it did not need. That is what
narrowing was papering over on `events`.

New rule (`heaviest_column` in the list writer; same wire format, same reader). The grid is
laid on the rows of the heaviest column the elements are written as, wherever it sits: for
struct elements the heaviest field, for list elements the inner offsets or the heaviest
column beneath them, whichever weighs more, found by walking down. A list's position on the
grid is where its first element starts in that column, which composes the offsets on the way
down. Nothing else changes: at every grid point the same pair of lists is anchored.

`x1m` is this grid, `x1mx` the same without narrowing; `g1m` and `g1mx` are E42's. Same V1,
same chunk rule and slots as E42. NVMe one run (`e43-*`), S3 two runs pooled (`e43-r1-*`,
`e43-r2-*`). Ratio to V1 with the list layout, minimum.

| NVMe | noindex | g1m | g1mx | x1m | x1mx |
| ---- | ------- | --- | ---- | --- | ---- |
| PolarSignals | 0.82 | 0.80 | 0.80 | 0.81 | 0.81 |
| StatPopGen | 1.00 | 1.00 | 1.01 | 1.01 | 1.01 |
| everything | 0.93 | 0.96 | 0.95 | 0.95 | 0.95 |
| 1% range | 0.63 | 0.62 | 0.63 | 0.64 | 0.64 |
| one row | 0.79 | 0.74 | 0.76 | 0.73 | 0.76 |
| filter 0.1% | 0.63 | 0.64 | 0.67 | 0.67 | 0.66 |
| filter 10% | 0.82 | 0.82 | 0.83 | 0.83 | 0.84 |
| `LIMIT 10` | 1.05 | 1.07 | 1.09 | 1.06 | 1.07 |

| S3 | noindex | g1m | g1mx | x1m | x1mx |
| -- | ------- | --- | ---- | --- | ---- |
| PolarSignals | 0.86 | 0.82 | 0.78 | 0.81 | 0.80 |
| StatPopGen | 0.93 | 0.76 | 0.75 | 0.75 | 0.75 |
| everything | 0.96 | 0.89 | 0.89 | 0.89 | 0.88 |
| 1% range | 0.88 | 0.66 | 0.65 | 0.63 | 0.62 |
| one row | 0.96 | 0.69 | 0.69 | 0.70 | 0.70 |
| filter 0.1% | 0.74 | 0.70 | 0.70 | 0.70 | 0.69 |
| filter 10% | 0.92 | 0.88 | 0.87 | 0.89 | 0.88 |
| `LIMIT 10` | 1.00 | 0.56 | 0.57 | 0.54 | 0.54 |

(The two filter rows are the shapes E42's tables call "filter 1%" and "filter 50%": `k = 7`
keeps 0.1% of the rows and `k < 100` keeps 10%.)

Single queries (S3, minimum):

| Query | noindex | g1m | g1mx | x1m | x1mx |
| ----- | ------- | --- | ---- | --- | ---- |
| `events` `LIMIT 10` (q809) | 1.10 | 0.85 | 0.98 | 0.82 | 0.79 |
| `multi_vec` `LIMIT 10` (q1009) | 1.02 | 0.45 | 0.45 | 0.37 | 0.37 |
| `deep` `LIMIT 10` (q709) | 0.96 | 0.36 | 0.41 | 0.36 | 0.31 |
| `structs` `LIMIT 10` (q409) | 1.12 | 0.62 | 0.60 | 0.59 | 0.52 |
| `deep` filter 0.1% (q703) | 0.81 | 0.68 | 0.68 | 0.64 | 0.64 |
| `heavy_tail` `LIMIT 10` (q209) | 1.06 | 0.63 | 0.63 | 0.62 | 0.94 |

Layout flatbuffer bytes, `g1m` then `x1m`: `structs` 594,936 and 580,120; `deep` 104,104 and
105,504; `events` 160,248 and 158,560; PolarSignals 84,616 and 87,120; the files whose
elements are not lists are unchanged (`short` 291,192, `heavy_tail` 228,920, `docs` 96,496,
`multi_vec` 106,408, StatPopGen 1,097,840).

- **Without narrowing, the leaf grid is as good as or better than narrowing on the old grid
  on every nested query**: `deep` `LIMIT 10` 0.31 (0.36 narrowed on `g1m`), `structs` 0.52
  (0.62), `events` 0.79 (0.85). On `g1m`, taking narrowing away cost `events` 0.85 to 0.98.
- **Minimums flatter `x1mx` on `events`.** The six iterations of q809 (ms): `x1m` 96, 89, 96,
  88, 90, 90; `x1mx` 105, 126, 108, 104, 99, 85; `g1mx` 132, 139, 133, 169, 134, 132;
  `noindex` 132, 148, 155, 129, 119, 144. So on that one query narrowing is still worth
  about 15 ms of 105 on a typical iteration, where on `g1m` it was worth 40 of 130.
- **`heavy_tail` q209 at 0.94 is noise, not narrowing.** Every configuration's iterations
  are a mix of about 26, 41 and 52 ms (`g1m` 52, 41, 40, 41, 41, 26; `g1mx` 42, 40, 27, 42,
  41, 26; `x1m` 42, 39, 26, 53, 42, 41; `x1mx` 51, 42, 40, 51, 42, 40), and the request trace
  taken in E42 showed the same requests and bytes with narrowing on and off. `x1mx` drew no
  26 ms iteration in six.
- **NVMe does not tell the grids apart**, as expected: it pays for neither rounds nor bytes.

## E44: narrowing removed (2026-12-16)

Narrowing was the one heuristic in the reader: a single short run of lists read the element
rows it was estimated to hold (the lists between two anchors taken as equally long, padded
by 2,048 rows or an eighth) instead of all the rows between the anchors, and read the rest a
round later when the estimate was wrong. It existed because the element rows between two
anchors multiplied at each nesting level (E26). With the grid laid on the leaf (E43) they do
not: an anchor names about one chunk of the heaviest column at every depth.

By E43's numbers, taking it away changes no suite and no shape by more than 0.01 on either
store, improves the nested `LIMIT` and point queries or leaves them level, and costs about
15 ms on a typical iteration of one query (`events` `LIMIT 10` on S3, 105 ms against 90),
which stays ahead of V1 (0.79 by minimum, about 0.9 by typical iteration) and of no index.

Removed: `ElementIndex::likely`, `position`, the pad and its constant, the `exact` argument
of `element_selection`, the sort of spans (runs are in order, so spans are merged as they are
made), `VORTEX_LIST_INDEX_EXACT`, and three tests of the estimate. 170 lines out, 18 in. The
index now has one reading rule: each run of lists reads the element rows between the anchors
around it. A read can no longer be wrong, so a list with an index never takes a second round
for elements.

The test of a nested list that finishes without the elements it asked for ahead is kept in
the form that can still happen: an inner list with a sparse index under an outer list with
none.

Checks on this tree: `cargo test -p vortex-scan --lib` 554 passed (575 before, less the 21
cases of the three removed tests); `cargo test -p vortex-layout --lib layouts::list` 94
passed on the E43 writer. `VORTEX_BENCH_CHECKSUM=1`, V1 on the old-index files against V2 on
the `x1m` files, NVMe (`ck44-*`): all 161 row counts equal (PolarSignals 13, StatPopGen 11,
listbench 137), 148 hashes equal, and the 13 that differ are the eleven `LIMIT 10` shapes
(no `ORDER BY`) and the two sums of doubles over an unnest (`structs` 31, `events` 43), as
in every earlier check.

## E45: why #12435 leads on StatPopGen q07 and q08 on NVMe (2026-12-16)

The one place #12435 was ahead of this branch (E42: 0.73 and 0.76 of V1 against 0.93 and
0.92). Both queries are `SELECT *` of one row, or of a 700-bp window, from a file of about
1,000 columns. Fifteen iterations each, NVMe, minimum and median in ms (`q7-*`, `q7f-*`):

| Build, files | q07 | q08 |
| ------------ | --- | --- |
| V1, list layout | 186.0, 189.7 | 191.7, 195.5 |
| This branch, leaf grid | 173.8, 176.1 | 181.0, 182.8 |
| This branch, index ignored | 177.8, 179.6 | 183.7, 186.0 |
| #12435, list layout | 138.8, 139.9 | 147.0, 148.8 |
| This branch, **no list layout** | 271.6, 273.0 | 278.2, 279.4 |
| #12435, **no list layout** | 228.3, 230.1 | 233.3, 235.4 |
| This branch + the two fixes below | **131.0, 132.9** | **137.2, 140.1** |

- **It is not list code.** #12435 is 43 ms ahead on files that hold no list layout at all,
  the same 35-43 ms it is ahead on the list files. The two branches' bases are 33 upstream
  commits apart, none in the scan.
- **It is two planning fixes for wide projections that #12435 carries** beside its list
  work: `minimal_covering_set` of the projected field paths compared every pair of paths
  (quadratic in the fields projected, paid by every scan that is planned), and comparing two
  bound expressions, or checking what a root is bound to, compared the scope's whole struct
  dtype once per root instead of once (`vortex-array/src/dtype/field.rs`,
  `expr/bound_expression.rs`).
- **Confirmed by applying just those two to this tree** (not committed): q07 174 to 131 ms
  and q08 181 to 137, which is 0.70 and 0.72 of V1 and 6% ahead of #12435. No other
  StatPopGen query moves by more than the minimum of fifteen iterations differs from the
  minimum of E43's four (0-7% lower; q10 9%, on iterations that span 227 to 282 ms).

So nothing in the list design is behind #12435. The two fixes are general, independent of
lists and not this branch's work: they should land on their own from #12435, and when they
do q07 and q08 improve here by the same 43 ms.

## E46: nested TPC-H on the final tree (2026-12-16)

The suite nothing was tuned on (E34), regenerated with the leaf grid (`/data/bench-x1m`,
2.0 GB) and read by the tree without narrowing. V1 reads the old files. NVMe five iterations
(`e46-*`), S3 three iterations in two pooled rounds on the simulator with shared bandwidth
(`e46-r1-*`, `e46-r2-*`). Geomean of 22 queries, ratio to V1, minimum and median:

| | index ignored | final tree | Behind V1 by 5% or more at the minimum |
| - | ------------- | ---------- | -------------------------------------- |
| NVMe | 0.93, 0.93 | 0.92, 0.92 | none (q22 1.01, 38 ms) |
| S3 | 1.02, 1.05 | 0.96, 0.99 | q09 1.05, q13 1.07, q19 1.05, q21 1.05, q22 1.09 |

Where E34 and E37 had it (0.90 on NVMe, 0.96 on S3 with shared bandwidth). Every table's
payload is one list of one struct per row, so a list read is a read of the whole column and
the index has little to add but the round: 0.96 against 1.02 without it.

(The first S3 attempt failed in all six runs with "completed without reading from simulated
S3": this suite reads `<root>/tpch-nested/` as the directory of one scale factor and shape,
so its root is a link to `.../10/list`, as in E37.)

## E47: real data, one day of GitHub Archive (2026-12-16)

The repository's `gharchive` suite: the 24 hourly files of 2024-10-01, 5,180,762 events,
2.2 GB of Parquet. The shape nothing synthetic here had: **lists inside structs** (the event
`payload` is a struct of about 700 leaves holding 11 lists, some three structs down), short
(4.4M commits in 3.07M pushes, at most 20), null on 40% of the rows, and their elements are
structs of barely compressible strings (`sha`, `message`, `url`).

Setting up took three tries, kept here for whoever repeats it: the suite's DuckDB conversion
runs out of memory on this 61 GB machine (in memory at 49 GiB, and on disk with a 28 GB limit
while it kept insertion order); it went through from a database on disk with
`preserve_insertion_order=false` and four threads. And the suite does not write the list
layout, so the first run compared two flat files: `VORTEX_BENCH_LIST_LAYOUT=1` now opts it in,
and the file then holds 11 list layouts (`/data/bench-ghlist`, 3.20 GB; without, 3.31 GB;
layout flatbuffer 597,720 bytes against 581,872).

Ten list queries (`gharchive-lists.sql` beside this file, run with
`VORTEX_BENCH_GHARCHIVE_SQL`): every list, lengths, one leaf, a leaf of a nested struct, a
0.24% filter on another column, the labels of pull requests (three structs deep), one row
by key, two sibling lists at 1.6%, `LIMIT 10`, and a count of null lists. V1 and V2 return
the same rows on the list file and on the flat one (nine equal hashes, and `LIMIT 10`).

NVMe, seven iterations, ratio to V1 on the list layout, minimum (`e47b-*`):

| Query | V1 list, ms | V1 flat | V2 flat | V2 list | V2 list, index ignored |
| ----- | ----------- | ------- | ------- | ------- | ---------------------- |
| L0 every list | 46.4 | 0.75 | 0.82 | 0.81 | 0.80 |
| L1 lengths | 46.2 | 0.77 | 0.81 | 0.82 | 0.82 |
| L2 one leaf | 55.0 | 0.81 | 0.85 | 0.83 | 0.83 |
| L3 nested leaf | 65.3 | 0.82 | 0.87 | 0.87 | 0.88 |
| L4 0.24% filter | 34.5 | 0.61 | 0.69 | 0.57 | 0.55 |
| L5 labels of PRs | 12.7 | 0.71 | 0.79 | 0.78 | 0.75 |
| L6 one row | 9.9 | 0.66 | 0.58 | 0.62 | 0.62 |
| L7 two lists, 1.6% | 49.1 | 0.67 | 0.64 | 0.48 | 0.46 |
| L8 `LIMIT 10` | 9.0 | 0.51 | 0.49 | **0.67** | 0.45 |
| L9 null lists | 4.6 | 1.35 | 1.39 | 0.95 | 0.97 |
| geomean | | 0.74 | 0.76 | 0.72 | 0.69 |

S3, four iterations in two pooled rounds (`e47b-r1-*`, `e47b-r2-*`):

| Query | V1 list, ms | V1 flat | V2 flat | V2 list | V2 list, index ignored |
| ----- | ----------- | ------- | ------- | ------- | ---------------------- |
| L0 every list | 358 | 0.95 | 0.96 | 0.98 | 1.08 |
| L1 lengths | 354 | 0.96 | 0.97 | 0.94 | 1.04 |
| L2 one leaf | 381 | 0.90 | 0.92 | 0.88 | 0.91 |
| L3 nested leaf | 411 | 0.84 | 0.87 | 0.89 | 0.94 |
| L4 0.24% filter | 409 | 1.03 | 1.02 | 0.95 | 1.03 |
| L5 labels of PRs | 169 | 0.68 | 0.64 | 0.82 | 1.03 |
| L6 one row | 118 | 0.85 | 0.77 | 0.88 | 1.14 |
| L7 two lists, 1.6% | 471 | 0.87 | 0.89 | 0.85 | 0.91 |
| L8 `LIMIT 10` | 79 | 0.30 | 0.35 | **1.18** | 0.42 |
| L9 null lists | 34 | 1.74 | 1.69 | 1.02 | 1.01 |
| geomean | | 0.85 | 0.85 | 0.93 | 0.92 |

- **V2 on the list layout is ahead of V1 on it on real data** on both stores, with one
  exception that is the next entry: `LIMIT 10`, where the index made it 1.18 on S3 and
  ignoring the index made it 0.42.
- **The index is worth its round here too** once `LIMIT` is set aside: one row 0.88 against
  1.14, labels 0.82 against 1.03, full reads 0.94-0.98 against 1.04-1.08.
- **For this data the list layout is not the faster storage.** Short sparse lists of wide
  string structs read as fast or faster from flat row chunks under either scan (V1 0.74 on
  NVMe and 0.85 on S3; the labels 0.64, one row 0.77): a flat chunk is one segment a row
  group, a shredded list is offsets and six leaf columns. The list layout wins where only
  part of a list is needed (null counts 0.95-1.02 against 1.35-1.74) and on filters on NVMe
  (0.48-0.57 against 0.61-0.69). That is the writer's choice of layout, not this branch's
  question, and it is the opposite of StatPopGen's long numeric lists (E1: flat 1.4-2.0x
  slower).
- The suite's own five queries (no list) on the list file: 1.07 of V1 on NVMe, all of it
  q02 (1.36, `distinct org.id ... limit 100`), which is as slow on the flat file.

## E48: an unfiltered `LIMIT` supplied once a file (2026-12-16)

Why `LIMIT 10` was 93 ms with the index and 33 without (request trace, `tr-gh8-*`): the
engine opens a file as 32 byte-range partitions and the pushdown (E5) gave each its own
first ten rows. All 32 raced, and the query ended when the first finished. Without an index a
partition reads its offsets and then one chunk of each leaf: 105 GETs and about 100 MB a
query, staggered, so the first partition's elements arrived before the crowd's. With the
index every partition asks for everything at once: 132 GETs and 152 MB in the same instant,
sharing the instance's bandwidth, so none finishes early. The same race is why `LIMIT 10`
was 1.07 of V1 on NVMe (E43): 32 partitions each plan and read.

The race is the waste, with or without an index: without a filter every row is output, so a
limit is the first rows **of the file**, and the partitions past them have nothing to add.
The opener now clips a partition's rows to the file's first `limit` rows instead of its own
(`rows.end.min(limit)` for `rows.end.min(rows.start + limit)`), and a partition left with no
rows returns before it plans or reads. Three lines in `vortex-datafusion`, a test that two
byte ranges of a file supply a limit of 3 as 3 and 0, and nothing list-specific.

Ratio to V1, minimum; NVMe seven iterations, S3 four in two pooled rounds (`e48-*`):

| `LIMIT 10` | NVMe before | NVMe now | S3 before | S3 now | S3 now, index ignored |
| ---------- | ----------- | -------- | --------- | ------ | --------------------- |
| listbench, 11 tables | 1.07 | 0.98 | 0.54 | 0.57 | 1.07 |
| `events` | | 0.60 | 0.79 | 0.57 | 1.30 |
| `deep` | | 0.65 | 0.31 | 0.47 | 1.24 |
| GitHub Archive L8 | 0.67 | 0.49 | 1.18 | 0.68 (47 ms) | 1.19 (83 ms) |
| StatPopGen q01 (`LIMIT 1`) | 1.00 | 1.04 | 0.51 (28 ms) | 0.65 (36 ms) | |

- GitHub Archive `LIMIT 10` on S3 goes from 93 ms to 47, and the index is now what it
  should be there: one round against two (47 ms against 83).
- **Where the reads are light the race was a hedge, and it is gone**: listbench on S3 0.57
  against 0.54, StatPopGen q01 36 ms against 28. Thirty-two partitions each drew a latency
  and the fastest won; one partition draws once. The price of the hedge was 32 times the
  requests on every such query and the collapse above when the reads are heavy, so one read
  it is. Both remain well ahead of V1 (55 ms on q01).
- What is left on NVMe (`short`, `fixed_long`, `heavy_tail`, `structs` at 1.15-1.29 on
  queries of 1-3 ms) is building the plan for the whole file, as before.

GitHub Archive on the tree with this change (`e48-*`; S3 pooled with E47's rounds for
everything but L8): V2 on the list layout is **0.70 of V1 on NVMe and 0.90 on S3** (0.86 by
median), ahead on every query but null counts on S3 (1.02).

## E49: what writing costs (2026-12-16)

The same Parquet converted to Vortex by `data-gen` three ways: the list layout with the
index, the list layout without it (`VORTEX_LIST_ANCHOR_BYTES=0`), and no list layout. Wall
and user CPU seconds of the whole conversion (reading Parquet included), two runs each, and
the bytes written (`e49.out`).

| Suite | Index: wall, CPU | No index | No list layout | Index bytes | List layout to flat, file size |
| ----- | ---------------- | -------- | -------------- | ----------- | ------------------------------ |
| StatPopGen SF 100 | 9.2 / 8.9 s, 127 s | 8.7 / 8.9 s, 128 s | 6.9 / 5.1 s, 70 s | 83,392 | 1.627 to 1.752 GB (0.93) |
| PolarSignals SF 1 | 4.6 / 4.5 s, 27 s | 4.5 / 4.5 s, 27 s | 1.3 / 1.3 s, 16 s | 25,032 | 659 to 670 MB (0.98) |
| GitHub Archive | 21.1 / 20.8 s, 315 s | 21.0 / 21.0 s, 315 s | 20.6 / 20.6 s, 355 s | 3,328 | 3.199 to 3.315 GB (0.96) |
| listbench SF 10, 11 tables | 96 / 92 s, 2,708 s | 94 / 92 s, 2,667 s | 83 / 84 s, 2,594 s | 404,032 | 21.07 to 20.91 GB (1.01) |

- **Recording the index costs nothing that can be measured**: wall and CPU are the same
  with and without it in every suite. Weighing the heaviest column reads the sizes of
  buffers the writer already holds.
- **The index is 0.0001% to 0.005% of the file.** GitHub Archive's 11 lists cost 3.3 KB
  between them: the lists are short and sparse, so few cells of any column are crossed.
- **The list layout itself costs write time** where lists are heavy: StatPopGen 8.9 s
  against 5.1-6.9 (CPU 127 s against 70), PolarSignals 4.5 s against 1.3. That is the cost of
  shredding (every leaf through its own repartition, dictionary and compressor), which was
  there before this branch. The files it writes are 2-7% smaller on the three real suites.

## E50: what the index reads beyond offsets-first on scattered filters (2026-12-16)

Asked whether the index is optimal. Every request of five `k = 7` (0.1%, scattered) queries was
traced on simulated S3 (shared bandwidth), V2 on the `x1m` files with the index and with
`VORTEX_LIST_INDEX=off`, three iterations and the warm-up totalled (`/data/logs/opt-*.tsv`).
One run each, so the times are indicative only.

| Query | Index: GETs, MB | Offsets first: GETs, MB | Bytes | Min ms, index / off |
| ----- | --------------- | ----------------------- | ----- | ------------------- |
| `docs` (q903) | 590, 3,759 | 1,278, 2,960 | 1.27x | 775 / 661 |
| `multi_vec` (q1003) | 996, 1,247 | 954, 997 | 1.25x | 429 / 462 |
| `heavy_tail` (q203) | 1,407, 2,639 | 1,689, 2,351 | 1.12x | 564 / 517 |
| `short` (q3) | 1,746, 4,602 | 2,049, 4,575 | 1.01x | 909 / 953 |
| `strings` (q503) | 787, 2,651 | 1,494, 2,654 | 1.00x | 586 / 601 |

**Where the extra bytes come from.** The first reading of that table blamed the anchors. A
count says otherwise. With a temporary counter in the list source (not committed), the same
queries on NVMe: segments asked for ahead, and how many of them the element scan then read.

| Query | List (elements) | Asked ahead | Needed | Bytes ahead / needed |
| ----- | --------------- | ----------- | ------ | -------------------- |
| `docs` (q903) | `utf8` | 1,181 | 1,106 | 1.07x |
| `heavy_tail` (q203) | `f32` | 845 | 845 | 1.00x |
| `multi_vec` (q1003) | inner, `f32` | 367 | 367 | 1.00x |
| | outer, `list<f32>` | 825 | 776 | 1.12x |
| `short` (q3) | `i64` | 6,408 | 6,395 | 1.00x |
| `strings` (q503) | `utf8` | 3,765 | 3,751 | 1.00x |
| `structs` (q403) | outer struct | 29,169 | 25,695 | 1.11x |
| | inner `{key, val}` | 8,189 | 6,943 | 1.00x |
| `events` (q803) | outer struct | 9,606 | 9,111 | 1.08x |
| | `{id, scores}` | 4,246 | 3,772 | 1.07x |
| | `utf8`, `f32` leaves | 829, 1,233 | 465, 1,231 | 1.01x, 1.00x |

No query read a segment that had not been asked for ahead: never a second round.

- **A list of one fixed-width column is exact** (`heavy_tail`, `short`, the inner list of
  `multi_vec`): every segment asked for is needed. `heavy_tail`'s 12% more bytes on S3 are the
  coalescer reading through gaps under 1 MiB between reads asked for together, which
  offsets-first asks for at different moments.
- **Variable-width strings cost 7%** (`docs`): chunks do not start on cell boundaries. The
  other 20 points of its 1.27x are the coalescer (its chunks are 0.87 MB, under the gap).
- **A list over several columns, or over another list, costs 7-12%** (`structs`, `events`,
  the outer list of `multi_vec`). The grid is the heaviest column's, and a run's bounds are
  about a cell of it wide. The columns cut elsewhere, and the inner list's own bounds for
  that wider range, give a chunk more than the run's own rows would. Which of the two it is
  in each case was not separated.
- So the anchors are within 0-12% of the bytes offsets-first reads, exact where there is one
  fixed-width column. What would close the rest: anchors on every column's grid, not only the
  heaviest (more anchors, still no coupling), or anchors at the chunk boundaries the element
  writer really cut (also ends the threefold over-fineness on dictionary-encoded strings, but
  the boundaries are known only once that writer finishes, and under a second list they are
  in inner-list rows). Neither is built.

Against #12435 at `96a6505ab` (the build measured in E39 and E45): its list source asks the
scan to compile the elements over exact rows once the offsets arrive (`Cx::compile`), where
this branch's list source runs a scan of its own and passes its reads on. The index and that
mechanism are independent: the index decides when bytes are asked for, deferred compilation
who runs the element pipelines. Reading ahead on top of `Cx::compile` has not been built.


## Clean branch and draft PR (2026-12-16)

`mk/list-layout-scan-v2` is this branch's scan, layout and DataFusion changes on current
`develop` (54 commits newer), as five commits, without `experiments/`, the synthetic suite or
the simulator: draft PR #13431. Differences from this branch's code:

- Every experiment switch is gone (`VORTEX_LIST_INDEX`, `VORTEX_LIST_ANCHOR_*`,
  `VORTEX_SCAN_*`, `VORTEX_PARTITION_CELLS`) and with them `ElementIndex::thinned`.
- The index's spacing is the file writer's `data_block_target_bytes`, no longer a constant of
  its own beside it.
- `vortex-hegel` was a normal dependency of `vortex-layout` here by mistake; it is a
  dev-dependency there.
- PolarSignals and StatPopGen are no longer pinned to V1 in the benchmark orchestrator.
  Nested TPC-H still is.

Checked on the clean branch: fmt with the pinned nightly, clippy with `-D warnings` and docs
with `-D warnings` for the four crates; `cargo test --lib` for `vortex-scan` (554),
`vortex-layout` (894), `vortex-file` (271) and `vortex-datafusion` (1,407); the orchestrator's
219 tests. Files regenerated by its `data-gen`, both suites, regular and compact, DataFusion
on NVMe, V2 against V1, minimum of five: PolarSignals 0.81 and 0.81, StatPopGen 1.01 and 0.97.

CI benchmarks: run 49835913460 (`pr-bench-sql.yml`, preset `pr-all`, benchmarks
`polarsignals statpopgen statpopgen-s3`). That is StatPopGen on NVMe and S3, regular and
compact, DataFusion and DuckDB, and PolarSignals regular on NVMe; CI has no compact or S3
entry for PolarSignals.

## E51: CI on the draft PR, and what DuckDB showed (2026-12-16)

CI benchmark runs on #13431 (96-core `c8gd.metal-24xl`; PR / `develop`, where `develop` runs
these suites on V1 with the list layout; hot = median after the first run).

DataFusion, the bar:

| Suite | Regular | Compact |
| ----- | ------- | ------- |
| PolarSignals SF 1, NVMe | 0.76 | not in CI |
| StatPopGen SF 100, NVMe | 0.97 | 0.96 |
| StatPopGen SF 100, S3 (real) | 0.73 | 0.78 |
| Nested TPC-H SF 1, NVMe | 0.94 | 0.95 |

Real S3 lands where the bandwidth-limited simulator put it (0.75).

Un-pinning a suite moves DuckDB to V2 with it, and DuckDB was slower: StatPopGen q06 1.63 and
q05 1.26 on NVMe, nested TPC-H 1.06 regular and 1.15 compact. Neither cause is in the list scan.

1. **Half the threads.** The DuckDB V2 scan (`vortex-duckdb/src/scan_v2.rs`) hands each thread
   two parts of a file (`CHUNKS_PER_THREAD = 2`, #11140, tuned on 4 vCPUs). A StatPopGen file
   is 64 parts, so 32 threads work where V1 uses 64: nothing to see on this 32-core box, 1.6x on
   96 cores. Locally, parts per thread 2 / 4 / 6 give q06 388 / 702 / 1,009 ms, and CI's V2
   time (385 ms) is this box's. Rule: a thread takes a second part only while more parts are
   left than the machine has cores. CI with it (`247aa55f7`): StatPopGen DuckDB 0.99 to 0.88
   (compact 1.04 to 0.92), S3 0.93 to 0.73 (0.96 to 0.84), q06 385 to 224 ms; nested TPC-H 1.06
   to 1.02 (1.15 to 1.08); flat TPC-H SF 1 level (1.02 / 0.98, mixed per query). Locally flat
   TPC-H SF 1 on DuckDB V2 goes 1.04 to 0.98 of V1 (compact 0.97 to 0.92).
2. **Elements decoded twice.** The DuckDB list exporter exports all of a list's elements in one
   call. V2 hands them back as one piece per stored chunk; the chunked exporter decodes each
   piece for its own exporter and then, the range crossing pieces, slices and decodes again
   (`exporter/chunked.rs`). Counted for nested q06 on compact: pco decodes 113M values on V2,
   85M on V1, the excess identical slices, and it tracks how often a part crosses a chunk
   (32K-row chunks 1.7x, 131K 1.33x, 262K 1.11x, 524K 1.06x). Decoding the elements whole
   first (`RecursiveCanonical`, four lines in `exporter/list.rs`): nested TPC-H compact 1.05 to
   0.94 of V1 locally, StatPopGen 0.81 to 0.77, compact 0.88 to 0.79.

Also from that run: DataFusion flat TPC-H SF 1 at 1.02, q16 1.08-1.09 in both formats. The
partition grid is the only change of this branch that touches a flat scan of a file of under
2.1M rows; locally it makes no difference (0.99-1.01 over two rounds, q16 1.00). Open until the
grid's own CI run.

Mistake to remember: `git add -A vortex-bench` with a 30 GB untracked data directory beside
the ignored `data/` wrote a 13 GB temporary pack before I stopped it. Stage paths by name.

### Split out (owner, 2026-12-16: "split those out as separate draft PRs but dont rebase 13431 on them yet")

| PR | Change |
| -- | ------ |
| #13441 | DuckDB: a second part per thread only when parts outnumber cores |
| #13442 | DuckDB: decode a list's elements once when exporting |
| #13443 | DataFusion: an unfiltered `LIMIT` from the first rows of a file, once |
| #13444 | Partition grid for a file of few rows |
| #13445 | `listbench` (all 11 tables; `docs` and `multi_vec` were missing from the dataset's table list and the README) |

Splitting showed the grid commit of #13431 carries a list-scan test
(`list_layouts_scan_like_any_other`) that fails without the list scan; #13444 leaves it out.
#13431 is untouched and still holds all of these but #13442 and #13445.

## Solution space, and where each branch stands (2026-12-16)

Kept up to date so the search is auditable. "Measured" names the experiment.

### How lists are stored

| Option | Status |
| ------ | ------ |
| Lists inside row chunks, not shredded (the flat layout) | Rejected, E1: 1.4-2.0x slower than shredded on StatPopGen under V1, 1.9x under V2. |
| Shredded, global offsets, nothing else (develop today, #12435) | Baseline, E2/E10: two read rounds per list level. Fine on NVMe, a round per level on S3. |
| Shredded + the average list length as a guess | Superseded, E10-E14: right for even lists read densely, misses 82% of segments on heavy-tailed lists, nothing for scattered rows. |
| **Shredded + sparse element index in the layout metadata** | **Current**, E15: one round at every depth, no misses. Anchors every 65,536 elements until E39; on the grid of the heaviest column's chunks since E42/E43; footer +8% (StatPopGen) to +40% (PolarSignals), 0.005% of the file. |
| Anchors every 65,536 elements | Superseded, E39: an anchor interval is 1/16 of a chunk of `int8` and 64 MB of 256-float vectors. |
| Anchors every 1 MiB of elements, greedily | Superseded, E42: anchors land nowhere in particular, so a read between two is two or three chunks. |
| Anchors on the grid of the list's own elements | Superseded, E43: under a second list a cell of inner lists spreads over many chunks of the leaf. |
| Anchors on every column's grid, not only the heaviest | Not built. E50: with several columns or another list under a list, the heaviest column's grid asks for 7-12% more bytes than a scattered filter needs; one fixed-width column is exact. Costs anchors (the sum of the columns' chunks). |
| Anchors thinned against the chunks the element layout really has | Not built. Would make the index exact where the writer dictionary-encodes the heaviest column (PolarSignals' is about three times what its chunks need): saves 20-60 KB a file, ties the list writer to the layouts beneath it. |
| Index in a segment of its own instead of the footer | Open. Costs a round unless it is in the file's tail read. Only worth it if the footer bytes are the problem (E25 measures how coarse the index can be). |
| Index derived from the offsets' zone maps (min and max per zone are element bounds) | Rejected on reasoning, though it needs no format change. Its granularity is list rows: a zone of 8,192 StatPopGen lists is 26M elements, 400 anchors' worth, so one variant would read 26 MB of genotypes. And the zone table is a segment: a round at scan start. |
| Chunk-local lists (every row chunk holds its own offsets and elements) | Not built. The same row-to-element map, paid for with a layout node per chunk and per field (about 30 B each) instead of 5 B an anchor, and with compression windows cut at row chunks. |
| Lengths instead of offsets (ORC, ListView) | Not built. Needs a prefix sum to find anything, so it needs the same index, and offsets already compress as deltas. |
| Repetition and definition levels (Parquet, Lance) | Rejected on research: a leaf then needs no separate offsets read, which the index already gives in one round, and assembling from levels costs more CPU than offsets. |
| Fixed-size lists for constant lengths | Not needed: the index is exact to the chunk whatever the lengths. |

Other formats reach the same structure by another road: Parquet's offset index (first row of
each page), ORC's row index (positions every 10,000 rows), Lance's repetition index. All are a
sparse map from rows to positions in the element stream. The anchors are that map, kept in the
footer so that it costs no read.

### How a scan reads them

| Option | Status |
| ------ | ------ |
| Offsets, then exactly the elements they name | The fallback path; what a file without an index does. |
| Everything between the anchors around the selection, with the offsets | **Current** for every selection, E15 and E44. Not announced by a filter, E28. |
| The rows one run probably holds, by interpolation | Removed, E44. It was needed while the rows between two anchors multiplied with depth (E17/E26); on the leaf grid (E43) it changes no suite and costs one query 15 ms. |
| Offsets first when the selection is scattered | Rejected, E27/E28: 3-8% on NVMe filters, minus 20% on S3. |
| Offsets first when the read is heavy | Rejected, E27: PolarSignals' heavy queries gain on S3 by an accident of file layout, StatPopGen loses 15-35%. |
| The average list length as a guess when there is no index | Deleted, E27: no file lacks the index. |
| Narrowing every run of a scattered selection | Rejected, E18. |
| Decode the superset and slice it, with no second scan of the elements | Rejected on reasoning: a file without an index still needs offsets-then-elements, so this would be a second path beside it. As built, the index only changes when the bytes are asked for; the lists are assembled the same way with or without it. |

### Scan engine (not list-specific, but the gaps were here)

| Option | Status |
| ------ | ------ |
| Chunks sized by leaf values, not rows | Kept, E9: 2M values a chunk, and 512 rows or more (E31). |
| 2M-value chunks with twice the slots | Best everywhere (E24), but the slots are the shared budget of every scan, and 2M with the budget unchanged loses on S3 (E25). |
| **Chunks that make up a slot of 16M values share it** | **Current**, E29 for heavy rows, E32 for light ones (`sparse` on S3 2.16x to 0.67x), 16M and not 4M since E38b (StatPopGen on S3 at 16 and 8 cores 0.89 to 0.82). The budget is untouched. |
| **Chunks cut finer for the cores pruning left idle** | **Current**, E41: 1% ranges 0.87 to 0.64 on NVMe; nothing pruned, nothing changes. |
| Smaller chunks for every scan (#12435) | Rejected, E39/E40: wins 1% ranges, loses a tenth on full scans and 10% filters. |
| Sizing by values only scans that read lists | **Current**, E32: every other scan gets upstream's chunks and slots exactly. Applied to all scans it takes V2 on flat data on S3 from 1.26x V1 to 1.10x; the engine owners' call. |
| A list's read-ahead announced by the filter | Removed, E28: every filtered shape on S3 gains 15-20%. |
| Withdrawing a filter's unneeded announcements | Removed, E31: worth 8-10% on single rows while lists registered their read-ahead (E24), nothing since they do not (E28). |
| Projection pieces as parallel planners | Rejected, E7: nested spawns run inline. |
| Reading close-together predicates with the zone maps | Measured, E24/E25, and removed (E31): PolarSignals on S3 0.85 to 0.72. Breaks the engine's read-only-what-pruning-keeps invariant, so it is the engine owners' call. |
| Offsets kept in their stored type | Kept, E24: four passes over every offsets buffer became two. |
| Partition grid, morsel rows, LIMIT pushdown, lengths from offsets | Kept, E4-E6, E13. |

### IO layer

**Out of scope (owner, 2026-12-15): "the 2mb coalescing change might be a pretty bad idea...
find ways not to drastically alter the core functionality. these should be general fixes."**
The read driver and the coalescer are upstream's again (`832c15993`); V1 and V2 are compared on
the same default IO. What E12 and E19-E22 measured stays in this log as an observation for
whoever owns the object-store defaults, with the caveat that it rests on the simulator's cost
of large GETs and says nothing about what requests cost in dollars.

| Option | Status |
| ------ | ------ |
| Late cut: emit a request only when a slot is free | Not this branch's. Measured E19-E22. |
| Object-store coalescing cap 16 MiB to 2 MiB | Not this branch's. Measured E20/E22; helps V1 4-14% too. |
| Cap sized by free slots (share rule) | Deleted, E22: no gain over the constant. |

## E52: the DuckDB thread rule on every suite (2026-12-16)

The extended CI run on #13441 (`cdbe24dc0`, the thread rule alone on `develop`, 96 cores).
PR ÷ `develop`, hot, DuckDB on Vortex V2; the Parquet control on the same engine in brackets.

| Suite | Regular | Compact |
|---|---|---|
| TPC-DS SF 1 NVMe | 0.94 (16 faster) [0.99] | 0.89 (53 faster) |
| TPC-DS SF 10 NVMe | 0.97 (8 faster, 3 slower) | |
| JOB NVMe | 0.97 (10 faster, 3 slower) | |
| TPC-H SF 1 NVMe | 1.00–1.01 | 0.97 |
| TPC-H SF 1 S3 | 1.01 | 0.95 |
| ClickBench, Appian, TSBS, TSM-Bench, Westermo, FineWeb NVMe | 0.97–1.03 | |
| **TPC-H SF 10 NVMe** | **1.11 (11 slower)** [1.00] | 1.05 |
| **TPC-H SF 10 S3** | **1.28 (15 slower)** [0.98] | 1.09 |

Suites that `develop` runs on V1 (StatPopGen, PolarSignals, nested TPC-H) do not exercise the
rule there; their DuckDB columns moved 0.86–1.06, which is the noise of the run.

**Cause of the SF 10 regression (reproduced).** The rule compares one file's queue with the
machine's cores. At SF 10 `lineitem` is 8 files and `orders` 2, each of 115 parts (others: 123,
92, 1, 1). A file's threads take a second part only while more than `cores` are left, so on 96
cores 96 of each file's 115 parts run with no part beside them, although the scan as a whole
(920 parts for `lineitem`) keeps every thread busy and no thread was idle to begin with. What is
lost is the overlap of one part's reads with another's compute.

Local A/B at 32 cores, TPC-H SF 10 NVMe, same binary with the rule switched by a temporary
environment variable, two rounds: rule on ÷ off 1.025 and 1.021 by best run (off against off
1.009). q06 1.08–1.10, q19 1.07–1.08, q16 1.04–1.09. Here 32 of 115 parts a file lose the second
part where CI loses 96 of 115, which fits 2% here against 11% there.

So the rule is right for a scan of one file of few parts and wrong for a file that others follow.
Not built: applying it only to the last file of a scan, or counting parts over the whole scan.

## E53: the element index in the V1 scan (2026-12-17)

**Correction (E54):** every run in this entry read `vortex-bench/data`, whose files carry the
index of before E43 (an anchor every 65,536 elements), not the final one. The findings about
V1's splits hold; the numbers, and above all `LIMIT 10`, are redone in E54 on `/data/bench-x1m`.

Question: is the index worth anything to V1 by itself? V1 reads a list in two rounds whenever it
reads less than the whole column (`project_all_bounded`: offsets, then the elements they bound),
one more per nesting level. Prototype on the local branch `mk/v1-list-index-proto` (one commit on
top of this branch, not pushed), switched by environment variables in one binary. Same files as
every other run. Ratio to plain V1, best run, two rounds pooled; simulated S3 with the limits of
E37.

Variants:
- **slice**: read the element rows between the anchors around the lists beside the offsets, then
  cut them to the lists' own rows. 45 lines.
- **ahead**: build that wider read without polling it, poll only its segments (a sharing segment
  source records them), then do V1's exact read, which finds them in flight. About 120 lines.
- **snap**: move each split point the list grid proposes forward to the next anchored list, so a
  split's lists hold exactly the element rows between two anchors. 20 lines. Combines with either.
- **anchors**: one split per anchored cell, no grid.

| | slice | ahead | slice + snap | slice + anchors |
|---|---|---|---|---|
| StatPopGen S3 | 0.81 | 0.84 | 0.81 | 0.89 |
| PolarSignals S3 | 0.94 | 0.94 | 0.94–0.98 | 0.93 |
| listbench S3: everything | 0.89 | 0.91 | 0.87–0.91 | 0.89 |
| listbench S3: 1% range | 0.78 | 0.84 | 0.78 | 0.75 |
| listbench S3: one row | 0.73 | 0.86 | 0.73 | 0.73 |
| listbench S3: filter 1% | 0.89 | 0.94 | 0.88 | 0.79 |
| listbench S3: limit 10 | 0.82 | 0.91 | 0.84 | 0.78 |
| StatPopGen NVMe | 1.00 | 1.03 | 1.00–1.01 | 1.38 |
| PolarSignals NVMe | 1.00 | 1.01 | 1.02–1.03 | 0.98 |
| listbench NVMe: everything | 1.13 | 1.16 | 0.96 | 1.04 |
| listbench NVMe: one row | 1.06 | 0.99 | 0.93 | 1.09 |
| listbench NVMe: filter 1% | 1.00 | 1.23 | 0.92 | 1.00 |
| listbench NVMe: limit 10 | 1.49 | 1.41 | 1.57–1.61 | 1.38 |

(V2 with the index on the same S3 runs: StatPopGen 0.77, PolarSignals 0.78.)

What it showed:
- **The index is worth a round to V1 on S3**: StatPopGen 0.81, one row 0.73, as V2 with and
  without the index had suggested.
- **V1's unit of work is about one index cell, so the wider range costs it on NVMe.** The string
  table is cut into 3,446 splits of about 55,000 elements, a cell is about 65,000, and each
  split's range from the index is two cells: 2.00 times the rows, and `strings` everything 2.11.
  On a `LIMIT 10` of `structs` the outer list asks its inner list for 1.44M lists where it needs
  3,526. V2 does not see this because its chunks are about 2M values.
- **Asking ahead without decoding is not the fix**: it still fetches the neighbouring cell for
  every split, is no better on NVMe, and is worse on S3, probably because some readers below the
  list (dictionary values) request nothing until polled, so their segments are not caught ahead.
  Not confirmed.
- **Snapping the splits is.** V1 places a list's splits by relative position (`only a
  task-sizing hint`), so every split lies across element chunks. Snapped to anchors, the range
  from the index is exact, and full scans are faster than plain V1 (deep 0.85, heavy_tail 0.91).
- **One split per anchor is too many splits**: StatPopGen q07/q08 2.3 on NVMe, `vectors` (a cell
  is 341 lists) everything 1.38 and one row 2.5. Cause assumed to be V1's cost per split; not
  profiled. The grid's cap on the split count earns its place.
- **Left over: `LIMIT 10` on NVMe**, 0.2–3 ms on queries of 1–3 ms: ten lists are still a whole
  cell, which the slice read decodes.

One V1 test differs with the prototype: `full_range_sparse_mask_crops_element_read` asserts two
segment requests on a five-list file with tiny element chunks; the index has no anchor inside it
and all five element chunks are read. Values are equal. All 94 list tests pass with the switch
off.

What V1 with the index needs from #13431: the index writer commit, the `ElementIndex` type
(construction and `element_range` only), and about 65 lines in the V1 list reader (slice + snap).
`develop` runs these suites on V1 in CI, so that PR would measure the index alone on real S3.

## E54: E53 on the files with the final index (2026-12-17)

Same binary and switches as E53, `DATA=x1m` (anchors on the leaf chunk grid). Ratio to plain V1,
best run, two rounds pooled, simulated S3 with the limits of E37.

| | slice | slice + snap | slice + anchors | V2 |
|---|---|---|---|---|
| StatPopGen S3 | 0.81 | 0.81 | 0.91 | 0.77 |
| PolarSignals S3 | 0.92 | 0.89 | 0.90 | 0.78 |
| listbench S3: everything | 0.91 | 0.90 | 0.91 | 0.86 |
| listbench S3: 1% range | 0.75 | 0.75 | 0.69 | 0.68 |
| listbench S3: one row | 0.70 | 0.70 | 0.70 | 0.71 |
| listbench S3: filter 1% | 0.90 | 0.94 | 0.83 | 0.78 |
| listbench S3: filter 50% | 0.92 | 0.91 | 0.92 | 0.85 |
| listbench S3: limit 10 | 0.64 | 0.67 | 0.64 | 0.61 |
| StatPopGen NVMe | 0.98 | 1.00 | 1.47 | 1.01 |
| PolarSignals NVMe | 1.00 | 0.99 | 1.05 | 0.80 |
| listbench NVMe: everything | 1.08 | 1.01 | 1.11 | 0.95 |
| listbench NVMe: 1% range | 1.03 | 1.00 | 0.92 | 0.64 |
| listbench NVMe: one row | 1.02 | 1.02 | 1.40 | 0.77 |
| listbench NVMe: filter 1% | 0.98 | 0.94 | 1.07 | 0.68 |
| listbench NVMe: filter 50% | 0.99 | 0.96 | 1.16 | 0.80 |
| listbench NVMe: limit 10 | 1.21 | 1.28 | 1.18 | 1.06 |

- **V1 with the index is within a few points of V2 on S3** wherever rounds decide: StatPopGen
  0.81 against 0.77, one row 0.70 against 0.71, limit 10 0.67 against 0.61. So most of V2's S3
  lead on these shapes is the index.
- **The final index halves the `LIMIT 10` cost on NVMe** (1.28 from 1.57) and turns it into a
  clear win on S3 (0.67 from 0.84). What is left on NVMe, snap against plain V1 in ms: `structs`
  2.6 to 4.9, `events` 3.4 to 5.3, `deep` 1.7 to 2.5, `heavy_tail` 1.2 to 1.8, the rest within
  0.1. On the old index the same queries read 2.6 to 5.5 times plain V1's bytes (E53 traces);
  not re-traced on these files.
- **Snapping still earns its place**: full scans 1.01 against 1.08, filters 0.94 to 0.96.
- **One split per anchor is still too fine**: StatPopGen 1.47 and one row 1.40 on NVMe.

Results agree: `VORTEX_BENCH_CHECKSUM=1`, plain V1 against each variant (E53's files),
PolarSignals 13, StatPopGen 11, nested TPC-H 22 and 125 of 137 listbench queries equal. The
other 12 differ between two runs of plain V1 itself: eleven `LIMIT 10` without `ORDER BY` and
q843, a parallel `SUM` of floats.
