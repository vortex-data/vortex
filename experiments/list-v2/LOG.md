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

## Experiments

(none yet)
