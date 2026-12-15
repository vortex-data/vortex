<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# List layout on scan V2: the design

Branch `mk/list-v2-exp`, written 2026-12-15. `LOG.md` beside this file has every experiment
(`E<n>` below); this is the design they led to. The code still carries experiment switches and
has not been through clippy, fmt or review.

## The design in short

Lists stay stored the way the writer already stores them: shredded into elements, offsets and
validity, recursively. The file gains one thing, and the scan gains one rule:

- **In the file:** each list layout's metadata holds a sparse **element index**: for about every
  65,536th element, which list starts there.
- **In the scan:** a list with an index asks for the elements it can need **in the same round
  as its offsets**, at every nesting depth. A list without one reads its offsets first.

The rest is sizing in the scan engine that lists exposed (a row of a list column can hold
thousands of values, and the engine sizes work by rows), plus three small independent fixes.
Nothing in `vortex-io`, the pruning, filter or projection planners, or the V1 scan is changed.

Ratio to V1 with the list layout on DataFusion, geomean of the best run (below 1 is faster):

| Suite | NVMe | Simulated S3 with shared bandwidth |
| ----- | ---- | ---------------------------------- |
| PolarSignals SF 1 | 0.82 | 0.82 |
| StatPopGen SF 100 | 1.01 (0.97 by median) | 0.75 |
| Nested TPC-H SF 10 (nothing was tuned on it) | 0.90 | 0.96 |
| Synthetic suite SF 10, full scans | 0.96 | 0.89 |

## The parts, and why each is there

"Without it" is the ablation on the final tree (E36 on NVMe, E37 on S3): the same build with
that one part switched off.

| # | Part | What it does | Without it |
| - | ---- | ------------ | ---------- |
| 1 | Recursive shredding | One column per leaf; a nested list is the elements of the list around it. Already the writer's. | V1 is 1.4-2.0x slower on StatPopGen with lists stored in row chunks (E1). |
| 2 | Element index | Maps any run of lists to the element rows that hold it, with no read. | See part 3: the index is only data. |
| 3 | Read-ahead rule | Asks for those element rows with the offsets: one round per list, not one per nesting level. | S3: StatPopGen 0.75 to 0.93, one row 0.71 to 0.98, `LIMIT 10` 0.54 to 0.99. NVMe: nothing. |
| 4 | Narrowing one run | A single short run reads the rows it probably holds, not everything between its anchors. | `LIMIT 10` on nested tables: 1.09 to 1.41 on NVMe. Nothing else moves. |
| 5 | Chunks sized by values | A scan that reads lists cuts chunks of about 2M leaf values, not a fixed number of rows. | PolarSignals NVMe 0.82 to 1.05 (q00 3.4x V1); 1% range reads 0.83 to 1.34. |
| 6 | Chunks sharing a slot | Chunks that together hold 4M values run concurrently in one of the driver's slots. | S3: StatPopGen median 0.78 to 1.03, full scans 0.89 to 1.07, `sparse` 1.88x V1. NVMe: nothing. |
| 7 | Lengths from offsets | `list_length` and `IS NULL` read offsets and validity only. | `array_length(v) > 50` up to 14x V1; `IS NULL` on sparse lists 7.4x (E4). |
| 8 | Finer partition grid | Byte partitions of a file of few rows are cut on fewer than 8,192 rows. | StatPopGen q09 1.41x and q10 1.78x V1 on NVMe: 20 of 32 partitions were empty (E13). |
| 9 | Unfiltered `LIMIT` in the scan | The scan reads the first rows only. | `LIMIT 10` 3-72x V1; StatPopGen q01 14x (E5). |

### 2. The element index

An anchor `(list, element row)` says "this list starts at this element row", which is that
list's stored offset. Offsets never decrease, so a run of lists lies between the anchor at or
before its first list and the anchor at or after its end.

- **Which lists are anchored.** The first list whose offset reaches each multiple of 65,536
  element rows, and the list before it when that one alone holds 65,536 elements or more. So
  anchors are spaced by elements: a column of empty lists has almost none, a column of huge
  lists has one per list. What the index names for a run starts less than one spacing before
  the run's elements and ends less than two after (property test).
- **Size**, since the objection to the footer was size. About 5 bytes an anchor as delta
  varints, at most 4,096 anchors (about 20 KB) per list layout; past that the writer doubles the
  spacing. Footers grew 2.6% (StatPopGen), 8% (PolarSignals) and 18% (`events`, four lists).
  A quarter of the anchors measured within noise (E26, E28), so this can be cut by four.
- **Compatibility.** Two optional fields in `ListLayoutMetadata` under the same layout ID. A
  reader that ignores them reads the same lists.

Why this and not something else:

| Alternative | Why not |
| ----------- | ------- |
| No index: offsets, then elements (develop, #12435) | A round per nesting level. Fine on NVMe, the whole S3 gap (part 3's numbers). It remains the path for files without an index. |
| Guess from the average list length | Built first (E10-E14). Missed 82% of segments on heavy-tailed lists and does nothing for scattered rows. Deleted. |
| Derive it from the offsets' zone maps | Needs no format change, but its grain is list rows: one zone of 8,192 StatPopGen lists is 26M elements. And the zone table is a segment, so a round at scan start. |
| Index in a segment of its own | Costs the round the index exists to save, unless it rides the footer read. Only worth it if footer bytes become the problem. |
| Chunk-local lists (offsets and elements per row chunk) | The same map, paid for with a layout node per chunk per field, and compression windows cut at row chunks. Not built. |
| Lengths instead of offsets (ORC, ListView) | Needs a prefix sum to find anything, so it needs the same index. |
| Repetition and definition levels (Parquet, Lance) | Saves the separate offsets read, which the index already gives in one round, and assembly from levels costs more CPU. |

Parquet's offset index, ORC's row index and Lance's repetition index are the same idea: a
sparse map from rows to positions in the element stream. The anchors are that map, kept where
it costs no read.

### 3. The read-ahead rule

The list source asks for its offsets and, in the same call, for the element segments between
the anchors around each run of selected lists. When the offsets arrive it scans exactly the
elements they name and finds the bytes already there. **The index changes when bytes are asked
for and nothing else**: lists are assembled identically with or without it, so there is one
code path.

- **Nesting.** An outer list's read-ahead maps through the inner index, so a list three levels
  deep is still one round.
- **Scattered selections.** Each run maps to its own anchor interval; a filter keeping 1% of
  rows reads the intervals that hold a kept row.
- **Not announced by the filter.** The engine's filter announces projection segments before it
  runs, and the coalescer then reads any that sit within 1 MiB of a predicate. A list's
  read-ahead is deliberately kept out of that: the source asks for it itself when it starts.
  Announced, every filtered shape on S3 was 15-20% slower (E28).

Alternatives:

| Alternative | Why not |
| ----------- | ------- |
| Offsets first when the selection is scattered | 3-8% on NVMe filters, 20% slower on S3 at every selectivity (E27, E28). One rule for both storages won. |
| Offsets first when the read is heavy | StatPopGen lost 15-35% on S3 (E27). |
| Decode everything between the anchors and slice it | Would be a second assembly path beside the one a file without an index needs. |
| Narrow every run of a scattered selection | Each run is short, so the estimate is wrong as often as lists are uneven (E18). |

One honest cost: on NVMe the index buys nothing, and for a 1% filter over long lists it reads a
little more than the offsets would name (0.68 against 0.65 of V1). Both are ahead of V1.

### 4. Narrowing a single run

Between two anchors the index interpolates. When a selection is one run and its estimate is
under half of what lies between its anchors, the source reads the estimate plus padding; a list
that proves the estimate wrong reads the rest a round later. It exists for `LIMIT` on nested
lists, where "everything between the anchors" multiplies at each level down. It is the most
heuristic piece of the design and earns its place on that one shape only.

### 5 and 6. Chunks by values, and chunks that share a slot

The engine cuts a scan into chunks of a fixed number of rows, each computed on one task and
each holding one slot of a shared budget while its reads are in flight. A row of StatPopGen
holds about 3,000 leaf values, so a chunk of a fixed number of rows was far too heavy for one
task. The best chunk size differed by two orders of magnitude between tables in rows, and was
about the same in values (E9).

- **Part 5:** from the plan's row counts alone (`values_per_row`, no IO), a scan whose
  projection reads a list cuts chunks of about 2M values, never more rows than upstream's
  chunk and never fewer than 512.
- **Part 6:** local disk wants about 2M values per task, object storage wants about 4M values
  in flight per slot. Rather than pick one, a slot carries 4M values and the chunks that make
  it up run in it together. The budget, its size and what it counts are untouched.

Every scan that reads no list gets upstream's chunks and slots exactly.

| Alternative | Why not |
| ----------- | ------- |
| 4M-value chunks, no sharing | Equal on S3 in every row (E37), but loses the NVMe win: PolarSignals 0.83 against 0.89, 1% range 0.83 against 0.99 (E29). |
| 2M-value chunks with twice the slots | Best everywhere (E24), but the slots are every scan's shared budget and not this work's to double. |
| Applying it to all scans | Takes V2 on flat data on S3 from 1.26x V1 to 1.10x (E32), but changes every scan. Left as a switch for the engine's owners. |
| Projection fields as parallel tasks inside a chunk | Nested spawns run inline in this engine (E7). |
| Smaller requests in the IO layer | Withdrawn. Real S3 showed the simulator was wrong about request size; see "Trust" below. |

### 7, 8, 9. Three independent fixes

Each fixes one thing V2 did that V1 did not, and none knows about the index. Parts 8 and 9 are
not list-specific: lists only made them visible, because a list file is large with few rows.

## What depends on what

```
1 shredding ──► 2 element index ──► 3 read-ahead ──► 4 narrowing
                                         │
                                         └─ needs two hooks in the pipeline compiler (below)

5 chunks by values ──► 6 slot sharing          7 lengths    8 grid    9 LIMIT
   (weights lists from the plan)                 (each stands alone)
```

- **3 needs 2**, and 2 is useless without 3. **4 needs 3** and can be deleted alone; the cost
  is `LIMIT` on nested tables.
- **6 exists because of 5.** With 4M-value chunks there is nothing to share. 5 works without 6
  on NVMe and loses on S3.
- **The index group (2-4) and the sizing group (5-6) are independent.** Either can land
  without the other: 2-4 is the S3 result, 5-6 is the NVMe result plus S3 throughput.
- **7, 8 and 9 depend on nothing** and could each be its own small PR.
- **2-4 also work under DuckDB's V2 scan** with no change (nested TPC-H 0.92x of DuckDB on V1).

## Which parts of the scan each touches

| Scan component | Parts | Change |
| -------------- | ----- | ------ |
| List layout writer (`vortex-layout/.../list/writer.rs`) | 2 | Records anchors while writing offsets. |
| List layout metadata (`.../list/plugin.rs`, golden file) | 2 | Two optional fields; a wire-format addition. |
| Layout to plan (`List::new_plan`) | 2 | Hands the index to the `ListPack` plan node as plain data. |
| `ListPack` plan node and its pipeline source (`vortex-scan/.../list_pack/`) | 3, 4 | The node had no pipeline implementation on develop; this is it. About 2,000 lines with tests. |
| Plan optimizer (`plan/optimize/registry.rs`) | 7 | One rewrite rule. |
| Pipeline compiler and scan (`execution/pipeline/`) | 3 | 40 lines: a source can record segments it reads ahead, an enclosing list can collect them, and a compile that only lists dependencies skips them. |
| Scan preparation (`prepare.rs`, `plan/weight.rs`) | 5, 6 | Chunk rows and chunks per slot, for scans that read lists. |
| Scan driver (`execution/driver.rs`) | 6 | 40 lines: consecutive chunks may share a slot. |
| Partitioning (`vortex-layout/src/scan/v2/mod.rs`) | 8 | Affects any file under 2M rows that an engine splits by bytes, lists or not. |
| DataFusion opener | 9 | 12 lines; affects any unfiltered `LIMIT`. |
| Pruning, filter and projection planners; chunk budget; `vortex-io`; V1 scan | none | Untouched. |

So three changes reach scans that read no list: the partition grid (8), the `LIMIT` pushdown
(9), and the compiler hooks (3), which nothing else calls. The grid has not been measured on
the flat suites.

## Tried and removed

- **Withdrawing a filter's unneeded announcements.** Worth 8-10% on single rows while lists
  were announced; nothing once they were not (E31).
- **Reading small predicates with the zone maps.** PolarSignals on S3 0.85 to 0.72, and the fix
  for q05 below. Removed because three upstream tests assert a scan reads only zone maps and
  the chunks pruning keeps. Recoverable from `02f9c19dc`.
- **Everything in the IO layer** (late cut, 2 MiB cap, cap by free slots). Reverted; the branch
  has no `vortex-io` diff.

## What is still behind V1

| Gap | Size | Cause | Whose |
| --- | ---- | ----- | ----- |
| PolarSignals q05 on S3 | 1.43x (80 ms against 55) | V2 prunes before asking for filter columns: one extra round. Reads no list. | Scan engine |
| StatPopGen q03-q05 on NVMe | 6-11% at best run, level at median | Same decode work in both profiles; V2's extra CPU is spread thinly across the engine. | Scan engine |
| `LIMIT 10` on NVMe | 1.09x, on 1-3 ms queries | V2 lowers the whole file's layout to a plan per query; `ListPack` is under 1% of it. | Scan engine |
| PolarSignals q03 against Lance | Lance 0.60x | The regex is not pushed into the Vortex scan. | DataFusion integration |

## Trust

- **Checked:** `cargo test -p vortex-scan --lib` passed (574). V1 and V2 return the same rows on
  all 139 synthetic queries and all 22 nested TPC-H queries.
- **Not run:** clippy, fmt, the `vortex-layout` tests on the final tree, the simulator's unit
  tests after its change.
- **S3 is simulated.** Conclusions that rest on the number of rounds (the index) are solid and
  understated: real S3 charged 160-200 ms per round on ranges it had not served recently,
  against the simulator's 17-25 ms. Conclusions about request size from the stock simulator
  were wrong and are withdrawn; the S3 column above uses the simulator with a shared bandwidth
  limit fitted to real S3 measurements from this instance, which still leans slightly towards
  V1's pattern.
- **One machine**, 32 cores, DataFusion. DuckDB was measured only on nested TPC-H and
  StatPopGen.
