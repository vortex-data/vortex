<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# List layout on scan V2: the design

Branch `mk/list-v2-exp`, rewritten 2026-12-16 after the index was redesigned (E39-E44) and
updated the same day for what it costs and how exact it is (E49, E50).
`LOG.md` beside this file has every experiment (`E<n>` below); this is the design they led to.
The code still carries experiment switches and has not been through clippy, fmt or review.

## The design in short

Lists stay stored the way the writer already stores them: shredded into elements, offsets and
validity, recursively. The file gains one thing, and the scan gains one rule:

- **In the file:** each list layout's metadata holds a sparse **element index**: which list
  starts at each boundary of the chunks its elements are written in.
- **In the scan:** a list with an index asks for the element chunks that hold the lists it
  reads **in the same round as its offsets**, at every nesting depth. A list without one reads
  its offsets first.

The rest is sizing in the scan engine that lists exposed (a row of a list column can hold
thousands of values, and the engine sizes work by rows), plus three small independent fixes.
Nothing in `vortex-io`, the pruning, filter or projection planners, or the V1 scan is changed.

Ratio to V1 with the list layout on DataFusion, geomean of the best run (below 1 is faster).
S3 is the simulator with shared bandwidth, two runs pooled.

| Suite | NVMe | Simulated S3 |
| ----- | ---- | ------------ |
| PolarSignals SF 1 | 0.81 | 0.80 |
| StatPopGen SF 100 | 1.01 | 0.75 |
| Nested TPC-H SF 10 (nothing was tuned on it) | 0.92 | 0.96 (0.99 by median) |
| Synthetic suite SF 10: everything | 0.95 | 0.88 |
| 1% of the rows, as a range | 0.64 | 0.62 |
| one row | 0.76 | 0.70 |
| 0.1% of the rows, scattered | 0.66 | 0.69 |
| 10% of the rows, scattered | 0.84 | 0.88 |
| `LIMIT 10` | 0.98 | 0.57 |
| GitHub Archive, one day: 10 list queries on real nested data | 0.70 | 0.90 |

## The parts, and why each is there

"Without it" is the same build with that one part switched off.

| # | Part | What it does | Without it |
| - | ---- | ------------ | ---------- |
| 1 | Recursive shredding | One column per leaf; a nested list is the elements of the list around it. Already the writer's. | V1 is 1.4-2.0x slower on StatPopGen with lists stored in row chunks (E1). |
| 2 | Element index | Maps any run of lists to the element chunks that hold it, with no read. | See part 3: the index is only data. |
| 3 | Read-ahead rule | Asks for those chunks with the offsets: one round per list, not one per nesting level. | S3: StatPopGen 0.75 to 0.93, one row 0.70 to 0.96, 1% range 0.62 to 0.88, `LIMIT 10` 0.54 to 1.00 (E43). NVMe: nothing. |
| 4 | Chunks sized by values | A scan that reads lists cuts chunks of about 2M leaf values, not a fixed number of rows. | PolarSignals NVMe 0.82 to 1.05 (q00 3.4x V1); 1% range 0.83 to 1.34 (E36). |
| 5 | Chunks sharing a slot | Chunks that together hold 16M values run concurrently in one of the driver's slots. | S3: StatPopGen median 0.78 to 1.03, full scans 0.89 to 1.07, `sparse` 1.88x V1 (E37). NVMe: nothing. |
| 6 | Finer chunks after pruning | When zone pruning drops most of a scan's rows, what is left is cut for the cores that pruning left idle. | 1% range 0.64 to 0.87 on NVMe, 0.64 to 0.73 on S3; `docs` 1% range 0.99 to 1.79 (E41). |
| 7 | Lengths from offsets | `list_length` and `IS NULL` read offsets and validity only. | `array_length(v) > 50` up to 14x V1; `IS NULL` on sparse lists 7.4x (E4). |
| 8 | Finer partition grid | Byte partitions of a file of few rows are cut on fewer than 8,192 rows. | StatPopGen q09 1.41x and q10 1.78x V1 on NVMe: 20 of 32 partitions were empty (E13). |
| 9 | Unfiltered `LIMIT` in the scan | The scan reads the first rows of each file, once. | `LIMIT 10` 3-72x V1; StatPopGen q01 14x (E5). Once per partition instead of once per file: GitHub Archive `LIMIT 10` on S3 1.18x V1 against 0.68 (E48). |

### 2. The element index

An anchor `(list, element row)` says "this list starts at this element row", which is that
list's stored offset. Offsets never decrease, so a run of lists lies between the anchor at or
before its first list and the anchor at or after its end.

**Which lists are anchored.** What a read costs is whole chunks, so what matters is where
anchors sit relative to chunk boundaries, not only how far apart they are (E39). The file
writer cuts every column into chunks of about 1 MiB uncompressed, and a column of one width
into chunks of one power of two of rows: `int64` 131,072, `float32` 262,144, 400-byte strings
8,192. The index is laid on that grid:

1. Take the heaviest column the elements are written as, wherever it sits: for struct
   elements the heaviest field; for list elements the inner offsets or the heaviest column
   beneath them, whichever weighs more. It is the column cut into the most chunks.
2. A cell is the power of two of that column's rows whose bytes come nearest 1 MiB, which is
   the chunk the writer cuts it into.
3. At every cell boundary, anchor the first list that starts at or after it, and the list
   before that one when it lies across the boundary.

A list's position on the grid is where its first element starts in that column, which
composes the offsets on the way down. So under two lists the grid is still the grid of the
leaf's chunks, and an outer list names about one chunk of the leaf, not one cell of inner
lists that spread over many (E43).

What the index gives for a run of lists starts less than one cell before the run's elements
and ends at most one cell after (property test, including nested positions). When chunks
start on cell boundaries, which they do for every fixed-width column, it is exactly the
chunks that hold the run.

**Size**, since the objection to the footer was size. About 5 bytes for the first anchor of a
pair and 2 for the second, as delta varints: about 7 bytes per uncompressed MiB of the
heaviest column, per list level, with no cap and no other constant. Each file written twice,
without and with the index (E49); "footer" is everything after the data, that is the dtype,
layout, statistics and footer segments, of which only the layout grows:

| File | Size | Footer without | Index adds | Footer growth |
| ---- | ---- | -------------- | ---------- | ------------- |
| GitHub Archive (11 lists in 700 leaves) | 3.2 GB | 861 K | 3.3 K | +0.4% |
| StatPopGen (about 500 lists) | 1.63 GB | 1,534 K | 83 K | +5.4% |
| PolarSignals (2 lists) | 659 MB | 100 K | 25 K | +25% |
| `short` | 1.74 GB | 390 K | 44 K | +11% |
| `structs` | 6.32 GB | 753 K | 102 K | +14% |
| `heavy_tail` | 1.87 GB | 293 K | 43 K | +15% |
| `fixed_long` | 257 MB | 90 K | 16 K | +17% |
| `events` (4 lists, 3 deep) | 2.02 GB | 190 K | 38 K | +20% |
| `multi_vec` | 2.42 GB | 124 K | 29 K | +23% |
| `deep` | 464 MB | 114 K | 34 K | +29% |
| `docs` | 1.60 GB | 87 K | 42 K | +49% |

The index is 0.0001-0.007% of a file. Its share of the footer is large where the footer was
small: few columns, much data. It adds no read on opening: the first read of a file is its
last 64 KiB, and every footer here was past that without the index.

Recording it costs no write time that can be measured: conversion of each suite takes the
same wall and CPU time with and without it (E49).

One known waste: a string column is weighed by its uncompressed bytes, and when the writer
dictionary-encodes it the chunks it really cuts are of codes, 524,288 rows each. Where
strings are the heaviest column the cells are then finer than any chunk, which costs index
bytes and nothing else: PolarSignals' index is about three times what its chunks need. Fixing
it is the second option below. It would save 20-60 KB a file.

**How exact it is** (E50). On 0.1% scattered filters, where a loose bound costs most, the
segments a list asked for ahead were counted against the segments its elements then needed:

| Elements under the list | Asked ahead that were not needed, in bytes |
| ----------------------- | ------------------------------------------ |
| One fixed-width column (`heavy_tail`, `short`, the inner list of `multi_vec`) | 0% |
| Dictionary-encoded strings (`strings`) | 0% |
| Variable-width strings (`docs`) | 7% |
| A struct of several columns (`structs`, `events`) | 7-11% |
| Another list (the outer list of `multi_vec`) | 12% |

No list in any of them needed a segment it had not asked for, so none took a second round.
The index is therefore exact for one fixed-width column and within about a tenth otherwise,
which is not the least possible. The anchors sit where the writer is predicted to cut the
heaviest column, and two things escape that: columns that are not cut on a power of two of
rows, and the other columns under the same list, which are cut elsewhere. Two ways to close
it, neither built:

- **Anchors on every column's grid**, not only the heaviest. More anchors (the sum of the
  columns' chunks, not the most of any one), same writer, same reader.
- **Anchors at the boundaries the element writer really cut.** Exact, and it ends the
  over-fineness below. But the boundaries are known only once that writer finishes, and under
  a second list they are in inner-list rows, so the list writer would have to keep every
  offset or be told each cut as it happens.

**Compatibility.** Two optional fields in `ListLayoutMetadata` under the same layout ID. A
reader that ignores them reads the same lists, and a file without them is read offsets
first. The four placements of anchors tried (E15, E39, E42, E43) share one wire format and
one reader; only the writer's choice of lists differs.

Why this and not something else:

| Alternative | Why not |
| ----------- | ------- |
| No index: offsets, then elements (develop, #12435) | A round per nesting level. Level with the index on NVMe, the whole S3 gap (part 3's numbers). It remains the path for files without an index. |
| Anchors every 65,536 elements (this branch until E39) | Right only where 65,536 elements happen to be a chunk. With 256-float vectors as elements an anchor interval is 64 MB: `multi_vec` 0.1% filter 1.26x V1 on S3, against 0.34 now. |
| Anchors every 1 MiB of elements, greedily (E39) | Fixes heavy elements, but anchors land nowhere in particular, so a read between two is two or three chunks where one would do: `heavy_tail` 0.1% filter 0.68 against 0.47 on the grid. |
| The grid on the list's own elements (E42) | Under a second list a cell of inner lists spreads over many chunks of the leaf; needed the estimate below to hide it. |
| Guess from the average list length | Built first (E10-E14). Missed 82% of segments on heavy-tailed lists and does nothing for scattered rows. Deleted. |
| Derive it from the offsets' zone maps | Needs no format change, but its grain is list rows: one zone of 8,192 StatPopGen lists is 26M elements. And the zone table is a segment, so a round at scan start. |
| Index in a segment of its own | Costs the round the index exists to save, unless it rides the footer read. Only worth it if footer bytes become the problem. |
| Chunk-local lists (offsets and elements per row chunk) | The same map, paid for with a layout node per chunk per field, and compression windows cut at row chunks. Not built. |
| Lengths instead of offsets (ORC, ListView) | Needs a prefix sum to find anything, so it needs the same index. |
| Repetition and definition levels (Parquet, Lance) | Saves the separate offsets read, which the index already gives in one round, and assembly from levels costs more CPU. |

Parquet's offset index, ORC's row index and Lance's repetition index are the same idea: a
sparse map from rows to positions in the element stream. The anchors are that map, kept where
it costs no read and cut where the element stream is cut.

### 3. The read-ahead rule

The list source asks for its offsets and, in the same call, for the element segments between
the anchors around each run of selected lists. When the offsets arrive it scans exactly the
elements they name and finds the bytes already there. **The index changes when bytes are asked
for and nothing else**: lists are assembled identically with or without it, so there is one
code path. There is one reading rule, and a read is never wrong, so a list with an index
never takes a second round for elements.

- **Nesting.** An outer list's read-ahead maps through the inner index, so a list three levels
  deep is still one round.
- **Scattered selections.** Each run maps to its own anchors; a filter keeping 0.1% of the
  rows reads the chunks that hold a kept row, and up to a tenth more ("How exact it is"
  above).
- **Not announced by the filter.** The engine's filter announces projection segments before it
  runs, and the coalescer then reads any that sit within 1 MiB of a predicate. A list's
  read-ahead is deliberately kept out of that: the source asks for it itself when it starts.
  Announced, every filtered shape on S3 was 15-20% slower (E28).

Alternatives:

| Alternative | Why not |
| ----------- | ------- |
| Read what a short run probably holds, by interpolating between anchors | Was in the design until E44. It existed because the rows between two anchors multiplied at each nesting level; on the leaf grid they do not. Removing it changed no suite by more than 0.01 and took 170 lines and the only heuristic out of the reader. Its one cost: `events` `LIMIT 10` on S3, about 105 ms against 90 at the median (V1: 120). |
| Offsets first when the selection is scattered | 3-8% on NVMe filters, 20% slower on S3 at every selectivity (E27, E28). One rule for both storages won. |
| Offsets first when the read is heavy | StatPopGen lost 15-35% on S3 (E27). |
| Decode everything between the anchors and slice it | Would be a second assembly path beside the one a file without an index needs. |

One thing the index does not decide: with read-ahead, a scan chunk's element reads are asked
for together, and the object store's coalescer reads through gaps under 1 MiB between them.
Offsets-first asks for the same reads as each list's offsets arrive, and they are not joined.
So on S3 a scattered filter can read more bytes in fewer requests than the segment counts
say: `docs` (one chunk is 0.87 MB) 1.27x the bytes in 0.46x the requests, of which the
anchors are 7 points; `heavy_tail` 1.12x in 0.83x, of which the anchors are none (E50). In
single runs those two were 9-17% slower than with the index ignored, and the other three
tables traced were 3-7% faster. That is the coalescer doing what it is set to do.

### 4, 5 and 6. Chunks by values, sharing a slot, and cut finer after pruning

The engine cuts a scan into chunks of a fixed number of rows, each computed on one task and
each holding one slot of a shared budget while its reads are in flight. A row of StatPopGen
holds about 3,000 leaf values, so a chunk of a fixed number of rows was far too heavy for one
task. The best chunk size differed by two orders of magnitude between tables in rows, and was
about the same in values (E9).

- **Part 4:** from the plan's row counts alone (`values_per_row`, no IO), a scan whose
  projection reads a list cuts chunks of about 2M values, never more rows than upstream's
  chunk and never fewer than 512.
- **Part 5:** local disk wants about 2M values per task; object storage wants many more in
  flight per slot. Rather than pick one, a slot carries 16M values and the chunks that make
  it up run in it together. The budget, its size and what it counts are untouched. 16M and
  not 4M because the bytes in flight scale with the slots, which are 4 per core: at 16 and 8
  cores StatPopGen on S3 went from 0.89 to 0.82 of V1 and nothing else moved (E38).
- **Part 6:** a filter that zone pruning answers leaves one or two chunks, so one or two
  cores decode them. The planner of a scan's chunks is made after pruning and knows the rows
  it kept: the cores left idle are `cores * pruned / rows`, and what was kept is cut into a
  chunk for each, down to 65,536 values. Nothing pruned, nothing changes.

Every scan that reads no list gets upstream's chunks and slots exactly.

| Alternative | Why not |
| ----------- | ------- |
| 4M-value chunks, no sharing | Equal on S3 in every row (E37), but loses the NVMe win: PolarSignals 0.83 against 0.89, 1% range 0.83 against 0.99 (E29). |
| 2M-value chunks with twice the slots | Best everywhere (E24), but the slots are every scan's shared budget and not this work's to double. |
| Smaller chunks for every scan (#12435 cuts 2^19 elements) | Wins 1% ranges on NVMe (0.72) and loses full scans and 10% filters by a tenth (1.03, 0.93), more on S3 (1.18, 1.21). Part 6 takes the win without the loss. |
| Cutting every filtered scan finer | The first form of part 6. A filter that prunes nothing was cut into 32: PolarSignals q01 and q03 1.13 and 1.29 (E41). |
| Applying it to all scans | Takes V2 on flat data on S3 from 1.26x V1 to 1.10x (E32), but changes every scan. Left as a switch for the engine's owners. |
| Projection fields as parallel tasks inside a chunk | Nested spawns run inline in this engine (E7). |
| Smaller requests in the IO layer | Withdrawn. Real S3 showed the simulator was wrong about request size; see "Trust" below. |

### 7, 8, 9. Three independent fixes

Each fixes one thing V2 did that V1 did not, and none knows about the index. Parts 8 and 9 are
not list-specific: lists only made them visible, because a list file is large with few rows.

Part 9 has one subtlety. An engine opens a file as a partition per core, and a limit handed to
each is each partition's first rows: 32 partitions race, and the query ends when one
finishes. Without a filter every row is output, so the limit is the first rows of the file,
and the partitions past them return nothing before they plan or read. With the race, a list's
read-ahead made things worse on real data (every partition asked for a chunk of every leaf in
the same instant: GitHub Archive `LIMIT 10` 93 ms on S3 against 33 with the index ignored);
without it the index is one round against two (47 ms against 83).

## Real data

One day of GitHub Archive (5.18M events, 3.2 GB), the shape nothing synthetic here had: 11
lists inside a struct of about 700 leaves, short, null on 40% of the rows, with elements that
are structs of barely compressible strings. Ten list queries, ratio to V1 on the list layout,
geomean of the minimum (E47, E48):

| | NVMe | Simulated S3 |
| - | ---- | ------------ |
| V2, list layout | 0.70 | 0.90 |
| V2, list layout, index ignored | 0.70 | 0.93 (one row 1.14 against 0.88) |
| V2, lists in flat row chunks | 0.76 | 0.88 |
| V1, lists in flat row chunks | 0.74 | 0.85 |

V2 is ahead of V1 on the list layout on every query but one at 1.02. But for this data the
list layout is not the faster storage under either scan: short sparse lists of wide string
structs read as fast from flat row chunks (one segment a row group, against offsets and six
leaf columns), and faster on point reads. The list layout wins where part of a list is
enough (null counts, filters). That is the writer's decision about when to shred, which this
work did not touch; StatPopGen's long numeric lists are the opposite case (E1).

## What depends on what

```
1 shredding ──► 2 element index ──► 3 read-ahead
                                         │
                                         └─ needs two hooks in the pipeline compiler (below)

4 chunks by values ──► 5 slot sharing          7 lengths    8 grid    9 LIMIT
        │                                        (each stands alone)
        └────────────► 6 finer after pruning
```

- **3 needs 2**, and 2 is useless without 3.
- **2 leans on the writer's chunking**: its cells are the chunks the file writer cuts
  (1 MiB uncompressed). If that target changes and the index's does not, reads are still
  right and only less exact. The two constants should be one.
- **5 exists because of 4.** With chunks as large as a slot there is nothing to share. 4 works
  without 5 on NVMe and loses on S3. **6 refines 4** and can be dropped alone.
- **The index group (2-3) and the sizing group (4-6) are independent.** Either can land
  without the other: 2-3 is the S3 result, 4-6 is the NVMe result plus S3 throughput.
- **7, 8 and 9 depend on nothing** and could each be its own small PR.
- **None of 2-6 depends on how the elements are run** once the offsets arrive: a scan
  inside the list source, as here, or #12435's deferred compilation (see "Against #12435").
- **2-3 also work under DuckDB's V2 scan** with no change (nested TPC-H 0.92x of DuckDB on V1,
  E34).

## Which parts of the scan each touches

| Scan component | Parts | Change |
| -------------- | ----- | ------ |
| List layout writer (`vortex-layout/.../list/writer.rs`) | 2 | Records anchors while writing offsets: about 380 lines with tests. |
| List layout metadata (`.../list/plugin.rs`, golden file) | 2 | Two optional fields; a wire-format addition. |
| Layout to plan (`List::new_plan`) | 2 | Hands the index to the `ListPack` plan node as plain data. |
| `ListPack` plan node and its pipeline source (`vortex-scan/.../list_pack/`) | 3 | The node had no pipeline implementation on develop; this is it. About 2,000 lines with tests. |
| Plan optimizer (`plan/optimize/registry.rs`) | 7 | One rewrite rule. |
| Pipeline compiler and scan (`execution/pipeline/`) | 3 | 40 lines: a source can record segments it reads ahead, an enclosing list can collect them, and a compile that only lists dependencies skips them. |
| Scan preparation (`prepare.rs`, `plan/weight.rs`) | 4, 5, 6 | Chunk rows, chunks per slot and the finest chunk, for scans that read lists. |
| Chunk planner (`execution/chunk.rs`) | 6 | 40 lines: the chunk size follows the rows pruning kept. |
| Scan driver (`execution/driver.rs`) | 5 | 40 lines: consecutive chunks may share a slot. |
| Partitioning (`vortex-layout/src/scan/v2/mod.rs`) | 8 | Affects any file under 2M rows that an engine splits by bytes, lists or not. |
| DataFusion opener | 9 | 15 lines; affects any unfiltered `LIMIT`, lists or not. |
| Pruning, filter and projection planners; chunk budget; `vortex-io`; V1 scan | none | Untouched. |

So three changes reach scans that read no list: the partition grid (8), the `LIMIT` pushdown
(9), and the compiler hooks (3), which nothing else calls. The grid has not been measured on
the flat suites.

## Against #12435

The head of `rk/scan-v2-list-layout`, built in a worktree with this branch's benchmark code,
on the same files (it ignores the index). It reads offsets first, cuts chunks of 2^19 list
elements and has no slot sharing. Ratio to V1, minimum (E42, so this branch before E43
and E44, which moved no row of this table by more than 0.02 but `LIMIT 10` on NVMe, 1.07 in
E43's run; #12435 on S3 is one run):

| | NVMe, this | NVMe, #12435 | S3, this | S3, #12435 |
| - | ---------- | ------------ | -------- | ---------- |
| PolarSignals | 0.79 | 0.82 | 0.79 | 0.85 |
| StatPopGen | 0.99 | 0.97 | 0.75 | 0.96 |
| everything | 0.96 | 1.03 | 0.88 | 1.18 |
| 1% range | 0.65 | 0.72 | 0.64 | 0.92 |
| one row | 0.76 | 0.76 | 0.70 | 0.98 |
| 0.1% scattered | 0.65 | 0.71 | 0.69 | 0.96 |
| 10% scattered | 0.82 | 0.93 | 0.87 | 1.21 |
| `LIMIT 10` | 1.13 | 1.04 | 0.53 | 1.01 |

- On S3 it pays a round per list level and is level with V1; the index is the difference.
- On NVMe the two are level on the acceptance suites. Its lead on StatPopGen is two queries,
  q07 and q08 (`SELECT *` of a few rows from 1,000 columns: 0.73 and 0.76 against 0.93), and
  it is **not list code**: it is 43 ms ahead on files with no list layout too. The cause is
  two planning fixes for wide projections that its branch carries (a quadratic covering set
  of field paths, and a 1,000-field dtype compared once per root). Applied to this tree they
  give 0.70 and 0.72 (E45). They are general and should land on their own.

### The mechanism: a scan inside the list source, or deferred compilation

Separate from the index is how the elements get read once the offsets say which they are.
#12435's head (`96a6505ab`, the build measured above) lets a source ask the scan to compile
more of the plan while it runs (`Cx::compile`): the elements become ordinary pipelines
feeding a new inlet of the list source. This branch's list source runs a scan of its own
over the elements and passes that scan's reads on as its own.

| | Deferred compilation (#12435) | Scan inside the source (this branch) |
| - | ---------------------------- | ------------------------------------ |
| List source | 323 lines | 358 lines |
| Engine code the mechanism needs | About 190 lines and 384 of tests | About 40 lines |
| Pipeline graph | Grows while the scan runs | Fixed before the scan runs |
| Who sees the element pipelines | The scan: its scheduling and validation | Only the list source; a chunk's elements are decoded inside its readiness check |
| Nested lists | Flat: more inlets on one scan | A scan inside a scan per level, each passing reads up |
| Reading ahead with the index | Needs a way for a deferred pipeline to pick up bytes asked for earlier, which the engine lacks | The list source owns both ends |

Performance does not separate them: on NVMe, where rounds do not matter, #12435 and this
branch with the index ignored are level (StatPopGen 0.96 and 0.98, PolarSignals 0.82 and
0.81, E39). That comparison also carries its chunk sizing and planning fixes, so the
mechanism alone was not isolated.

Deferred compilation is the better home for this if the engine's owners accept a graph that
grows at run time, mainly for nesting and for the scan seeing the work; that is their
decision and no measurement here makes it. **The index, the read-ahead rule and the sizing
(parts 2-6) do not depend on which mechanism is used.** Moving the read-ahead onto
`Cx::compile` has not been built.

## Tried and removed

- **Reading what a short run probably holds** (narrowing). See part 3.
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
| PolarSignals q05 on S3 | 1.4x (80 ms against 55) | V2 prunes before asking for filter columns: one extra round. Reads no list. | Scan engine |
| StatPopGen q03-q05 on NVMe | 6-11% at best run, level at median | Same decode work in both profiles; V2's extra CPU is spread thinly across the engine. | Scan engine |
| `LIMIT 10` on NVMe | 0.98 over eleven tables, 1.15-1.29 on four, on 1-3 ms queries | V2 lowers the whole file's layout to a plan per query. | Scan engine |
| PolarSignals q03 against Lance | Lance 0.60x | The regex is not pushed into the Vortex scan. | DataFusion integration |

## Open

| Question | State |
| -------- | ----- |
| Make the index exact for several columns and variable widths | Two options under "How exact it is". Worth at most a tenth of the bytes of a scattered filter. Not built. |
| Footer bytes on files with few columns (`docs` +49%, PolarSignals +25%) | The exact-boundary option cuts PolarSignals' 25 K to about 8 K. Doubling the 1 MiB spacing halves every index; its cost on point reads is not measured. |
| When to shred | On GitHub Archive, short sparse lists of string structs read as fast from flat row chunks. The writer's decision, not touched. |
| Which mechanism runs the elements | See "Against #12435". The engine owners' decision. |
| Real S3 | The acceptance suites have only run on the simulator. Needs a writable bucket. |

## Trust

- **Checked:** `cargo test -p vortex-scan --lib` passed (554),
  `cargo test -p vortex-layout --lib layouts::list` passed (94) and
  `cargo test -p vortex-datafusion --lib persistent::opener` passed (81) on the final code. V1 on the
  old files and V2 on the files with the new index return the same rows on all 161 queries of
  the three suites (148 equal hashes; the 13 others are the `LIMIT 10` shapes without an
  `ORDER BY` and two sums of doubles, whose last bits follow the order of the batches).
- **Not run:** clippy, fmt, the simulator's unit tests after its change.
- **S3 is simulated.** Conclusions that rest on the number of rounds (the index) are solid and
  understated: real S3 charged 160-200 ms per round on ranges it had not served recently,
  against the simulator's 17-25 ms. Conclusions about request size from the stock simulator
  were wrong and are withdrawn; the S3 column above uses the simulator with a shared bandwidth
  limit fitted to real S3 measurements from this instance, which still leans slightly towards
  V1's pattern.
- **Noise.** A suite's geomean repeats within 0.01-0.02. Single queries under 50 ms on S3 do
  not: `heavy_tail` `LIMIT 10` gives 26, 41 or 52 ms in any configuration.
- **One machine**, 32 cores, DataFusion; the sizing was also checked at 16, 8 and 4 cores
  (E38: never behind V1 on NVMe; StatPopGen on S3 0.75 at 32 cores, 0.82 at 16 and 8).
  DuckDB was measured only on nested TPC-H and StatPopGen.
