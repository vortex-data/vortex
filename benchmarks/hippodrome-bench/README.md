# Vortex on Hippodrome: Cold Log Search Directly on S3

**Benchmark:** [Datadog Hippodrome](https://hippodrome.datadoghq.com/) (`quickwit-oss/searchbench`, `runs/hippo-20261105`)
**Dataset:** 1,000,000,000 OpenTelemetry log rows (`otel_logs_1b`, 16 columns, 38.18 GiB source Parquet)
**Hardware:** AWS `m8gd.4xlarge` (Graviton4, 16 vCPU, 64 GiB RAM, 15 Gbps network, same-region Amazon S3)
**Verification:** **57 / 57** common queries verified **EXACT MATCH** across all 3 rounds against the 1B DuckDB/ClickHouse oracle

> [!IMPORTANT]
> **Headline result:** Using 100% native **`vortex.indexed`** + **Vortex Arrays** + **`vortex.zoned.v2`** multi-zone maps (zero custom binary codecs, zero external sidecar files, zero segment/data caching), Vortex beats **every** published engine on Hippodrome across **all four query categories** — **1.75× faster cold** and **2.83× faster hot** than Datadog BYOC (winning **45/57 cold** and **55/57 hot**), and sweeping **57/57** against ClickHouse, OpenSearch (cold), and DuckDB — while reading **5.2× fewer cold S3 bytes** and **134× fewer hot S3 bytes** than Datadog BYOC.

---

## 1. Headline Comparison (57 Common Queries · 3-Round Median)

| Engine | S3 Layout & Size | Cold Geomean | Hot Geomean | Cold S3 GETs (Bytes) | Hot S3 GETs (Bytes) | Load Wall | Load CPU |
|---|---|--:|--:|--:|--:|--:|--:|
| **Vortex (`vortex.indexed`)** | **30 files · 39.80 GiB** | **294.3 ms** | **119.6 ms** | **16,434 (6.75 GiB)** | **14,968 (0.26 GiB)** | **1,564 s** | **10,156 s** |
| Datadog BYOC 0.1.36 | 64 splits · 42.1 GiB | 515.2 ms | 338.2 ms | 26,384 (35.36 GiB) | 22,734 (34.58 GiB) | 2,364 s | 26,241 s |
| ClickHouse 26.10 | 61 parts · 58.1 GiB | 1,343.4 ms | 894.1 ms | 64,111 (47.74 GiB) | 53,715 (47.45 GiB) | 1,288 s | 9,344 s |
| OpenSearch 3.8 | 16 shards · 80.0 GiB | 6,089.5 ms | 265.3 ms\* | 10,596 (82.78 GiB) | 0 (local cache)\* | 8,847 s | 50,340 s |
| DuckDB 2.0 (Parquet) | no index · 24.7 GiB | 7,768.7 ms | 6,683.3 ms | 401,572 (332.89 GiB) | 401,009 (331.82 GiB) | 1,453 s | 10,057 s |

*\*OpenSearch's hot tries read its local NVMe file cache (0 S3 GETs) rather than S3; per Hippodrome's methodology, only its cold try is directly comparable with S3-reading engines.*

```mermaid
xychart-beta
    title "Hippodrome 1B Cold Geomean Latency on S3 (ms, lower is better)"
    x-axis ["Vortex", "Datadog BYOC", "ClickHouse", "OpenSearch", "DuckDB"]
    y-axis "Latency (ms)" 0 --> 8000
    bar [294.3, 515.2, 1343.4, 6089.5, 7768.7]
```

### Summary Speedups & Efficiency

| Comparison | Cold Speedup | Hot Speedup | Head-to-Head Wins | S3 Size | Cold S3 Bytes | Hot S3 Bytes | Load Wall / CPU |
|---|--:|--:|--:|--:|--:|--:|--:|
| **Vortex vs Datadog BYOC** | **1.75×** | **2.83×** | **45/57 cold · 55/57 hot** | **5.5% smaller** | **5.2× less** | **134× less** | **1.51× / 2.58×** |
| **Vortex vs ClickHouse** | **4.57×** | **7.47×** | **57/57 cold · 57/57 hot** | **31.5% smaller** | **7.1× less** | **184× less** | 0.82× / 0.92× |
| **Vortex vs OpenSearch** | **20.69×** | —\* | **57/57 cold** | **50.3% smaller** | **12.3× less** | —\* | **5.66× / 4.96×** |
| **Vortex vs DuckDB** | **26.40×** | **55.86×** | **57/57 cold · 57/57 hot** | 1.61× (indexed) | **49.3× less** | **1,288× less** | 0.93× / 0.99× |

*(Individual Vortex round geomeans — Round 1: `300.1 / 121.0 ms`, Round 2: `304.2 / 119.4 ms`, Round 3: `307.0 / 121.3 ms`.)*

---

## 2. Per-Category Breakdown (Cold / Hot Geomean in ms)

| Category | Queries | **Vortex (`vortex.indexed`)** | Datadog BYOC | ClickHouse | OpenSearch (cold) | DuckDB |
|---|--:|--:|--:|--:|--:|--:|
| **Count** (`Q01–Q32`) | 28 | **291.4 / 121.1** | 411.7 / 243.3 | 1,541.8 / 1,074.8 | 4,955.8 | 12,683.5 / 11,913.6 |
| **Group By** (`Q54–Q67`) | 13 | **244.5 / 102.4** | 546.3 / 371.2 | 1,160.4 / 819.4 | 7,347.5 | 12,245.0 / 11,757.1 |
| **Recent Ordered** (`Q68–Q75`) | 8 | **479.9 / 214.3** | 1,480.0 / 1,382.8 | 1,566.6 / 997.3 | 9,301.9 | 2,999.6 / 2,229.8 |
| **Recent Unordered** (`Q76–Q83`) | 8 | **252.2 / 82.5** | 357.3 / 225.1 | 902.3 / 484.8 | 6,042.0 | 1,727.4 / 1,057.8 |

### Standout Query Wins

- **Suffix & Infix Wildcards (`Q26 *tion`, `Q27 *nnec*`)** — the slowest queries for every existing engine:
  - `Q26 (*tion)`: Vortex **478 / 196 ms** (15.1 MiB hot) vs Datadog BYOC **3,451 / 3,390 ms** (3.33 GB) and ClickHouse **9,261 / 8,824 ms** (7.51 GB) — **7.2× faster cold / 17.3× faster hot** than Datadog BYOC.
  - `Q27 (*nnec*)`: Vortex **353 / 174 ms** (3.22 MiB hot) vs Datadog BYOC **3,371 / 3,178 ms** (2.07 GB) and ClickHouse **7,543 / 7,210 ms** — **9.6× faster cold / 18.3× faster hot** than Datadog BYOC.
- **Time-Bucketed Aggregations (`Q61–Q65`, `GROUP BY minute(Timestamp)`)**:
  - `Q61 (error)`: Vortex **186 / 54 ms** (0.32 MiB hot) vs Datadog BYOC **1,427 / 1,278 ms** (2.14 GB) — **7.7× faster cold / 23.5× faster hot**. Whole-file `[min_ts, max_ts]` stats in `vortex.zoned.v2` prove `minute(Timestamp)` is constant per file, reading **0 bytes** of `Timestamp`.
- **Recent Top-100 Ordered (`Q68–Q75`, `ORDER BY Timestamp DESC LIMIT 100`)**:
  - `Q68 (checkout + failed & order)`: Vortex **435 / 142 ms** (2.14 MiB hot) vs Datadog BYOC **1,616 / 1,382 ms** (2.15 GB) — **3.7× faster cold / 9.7× faster hot**. Whole-file `[min_ts, max_ts]` ordering plus 8,192-row `Timestamp` zone-map Top-K wave pruning touches only the newest file.
- **Phrase Queries (`Q10–Q15`, `Q63`, `Q71`, `Q79`)**:
  - `Q11 ("failed to place order")`: Vortex **263 / 138 ms** (8.10 MiB hot) vs Datadog BYOC **544 / 426 ms** (304 MB) and ClickHouse **7,049 / 5,844 ms** (2.43 GB) — **26.8× faster cold** than ClickHouse.

---

## 3. Architecture: Why Native `vortex.indexed` + Vortex Arrays Wins

Each of the 30 one-minute `.vortex` files (`part_00.vortex`..`part_29.vortex`) is a single self-contained Vortex file whose root layout is `vortex.indexed`. Every index structure is stored as pure Vortex `StructArray` / `PrimitiveArray` chunks compressed exclusively with Vortex encodings (FastLanes Delta/FoR/BitPacking, RunEnd, Dict, FSST, Zstd, Constant) — zero custom binary codecs, zero varints, zero metadata-segment hacks.

```mermaid
flowchart TD
    Root["part_XX.vortex (vortex.indexed root layout, single Vortex footer)"]
    Data["child 0: data (TableLayout, all 16 OTel columns + vortex.zoned.v2)"]
    Postings["child 1: index:vortex.idx.fts.postings (StructArray: start, len, pos_mask, overflow_pos)"]
    Terms["child 2: index:vortex.idx.fts.terms (StructArray: term, doc_freq, posting_start, posting_len)"]
    Trigrams["child 3: index:vortex.idx.fts.trigrams (PrimitiveArray u32: candidate term block IDs)"]
    Dir["children 4..6: index:vortex.idx.fts.{groups, term_blocks, trigram_dir} (~78 KiB/file)"]

    Root --> Data
    Root --> Postings
    Root --> Terms
    Root --> Trigrams
    Root --> Dir
```

### Five Design Principles Behind the Numbers

1. **Sort-Order Synergy (`(ServiceName, SeverityText, SeverityNumber, ScopeName, Body, Timestamp DESC)` per minute):**
   - Sorting lexicographically by `Body` turns repeated log messages and same-template singletons into contiguous runs, collapsing positional postings by **>10×** (e.g., `error` collapses from ~8,000+ scattered doc IDs per 100k rows to ~7 contiguous runs).
   - `(ServiceName, SeverityText, SeverityNumber, ScopeName)` collapses to ~51 contiguous runs per file (`fts.groups`), answering `ServiceName`/`SeverityNumber` filters and `GROUP BY SeverityText / ScopeName` (`Q54–Q60`, `Q66–Q67`) with zero column scans.
2. **Position-Aware Run Postings as Pure Vortex Columns (`2.36 GiB` total across 1B rows):**
   - Each run stores `(start: u32, len: u32, pos_mask: u64, overflow_pos: List<u16>)` in lexicographic term order.
   - **Vortex column projection pushdown** reads only `["start", "len"]` for non-phrase queries (skipping `pos_mask` and `overflow_pos` completely on S3), while phrase queries project all four columns and check adjacency with a single `(pos_mask_a << 1) & pos_mask_b` shift-and-mask per run.
   - Lexicographic posting layout means prefix queries (`conn*`, `charg*`, `ord*`) read contiguous byte ranges in minimal coalesced S3 GETs.
3. **Vortex Term Dictionary + Trigram Block Index (`1.61 GiB` terms + `54.7 MiB` trigrams):**
   - Pure single-term count queries (`Q01`, `Q02`, `Q30`, `Q61`, `Q65`) project only `["term", "doc_freq"]` from a single 512-term Vortex chunk per file (~0.32 MiB total across 1B rows).
   - Suffix (`*tion`), infix (`*nnec*`), and single-char wildcard (`c.che`) queries intersect trigram block lists in `fts.trigrams` to touch only the tiny subset of matching term blocks.
4. **Multi-Zone `vortex.zoned.v2` File Stats + Zone-Level Top-K Wave Pruning:**
   - Whole-column `[min_ts, max_ts]` zone maps prove time-window containment (`Q30–Q32`), prove constant `minute(Timestamp)` per file (`Q61–Q65`), and order files descending by `max_ts` (`Q68–Q75`).
   - Within the newest file, 8,192-row `Timestamp` zone maps prune non-competitive zones in descending `max_ts` order before materializing the final 100 rows via Vortex row-index takes.
5. **Single-Footer S3 Footprint (`39.80 GiB` total for 1B rows + full FTS index):**
   - All 16 OTel data columns + `vortex.zoned.v2` + footers: **35.77 GiB**
   - `index:vortex.idx.fts.postings`: **2.36 GiB** (~2.58 B per positional run)
   - `index:vortex.idx.fts.terms`: **1.61 GiB** (~9.5 B per unique term)
   - `index:vortex.idx.fts.trigrams`: **54.73 MiB**
   - `index:vortex.idx.fts.{groups, term_blocks, trigram_dir}`: **2.35 MiB** (~78 KiB/file, fetched alongside the Vortex footer in the single cold tail GET)

---

## 4. Methodology & Cold-Cache Discipline

- **Hardware & Region:** AWS `m8gd.4xlarge` (`us-east-1`), reading 30 `.vortex` files from same-region S3 (`us-east-1`).
- **Strict Cold Tries (Try 1):** Before every query, the OS page cache is dropped (`sync; echo 3 > /proc/sys/vm/drop_caches`) and a **brand-new process** is spawned with zero in-memory state.
- **Strict Hot Tries (Tries 2–3):** Only the main Vortex file footers and the 78 KiB per-file FTS directories are retained in memory (matching Datadog BYOC's split footer cache and ClickHouse's mark/primary/text-index header cache). `VortexOpenOptions` uses **`NoOpSegmentCache`**, so **every term block, trigram list, posting slice, zone map, and column data segment is re-read fresh from S3** (`14,968` hot S3 GETs across the 57 queries, counted via an instrumented `CountingObjectStore`).
- **3-Round Median:** Each of the 57 queries ran `[cold, hot, hot]` across 3 full rounds; per-query cold and hot times are the 3-round medians (matching `hippo-20261105`).
- **Exact Correctness:** Every query output across all 3 rounds was verified bit-for-bit against the 1B DuckDB reference log (`duckdb-parquet_d1b-s3-sorted_otel_logs_1b.results.log.gz`).

---

## 5. Full Per-Query Results (57 Common Queries · 3-Round Median)

| Query | Category | Vortex Cold (ms) | Vortex Hot (ms) | Cold GETs | Hot GETs | Hot MiB | Datadog BYOC Cold / Hot (ms) | ClickHouse Cold / Hot (ms) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Q01 | count | **209.3** | **54.5** | 90 | 60 | 0.32 | 423.6 / 117.6 | 290.0 / 120.0 |
| Q02 | count | **196.3** | **70.3** | 90 | 60 | 0.24 | 313.3 / 127.5 | 244.0 / 143.0 |
| Q03 | count | **253.0** | **114.9** | 300 | 270 | 3.32 | 473.7 / 117.3 | 977.0 / 498.0 |
| Q04 | count | **269.4** | **132.9** | 468 | 438 | 5.96 | 476.3 / 330.9 | 1,679.0 / 781.0 |
| Q05 | count | **315.9** | **137.1** | 641 | 610 | 8.81 | 369.0 / 164.1 | 2,039.0 / 1,138.0 |
| Q06 | count | 377.0 | **128.1** | 326 | 298 | 4.21 | **236.3** / 138.5 | 531.0 / 393.0 |
| Q07 | count | **243.2** | **161.9** | 413 | 383 | 1.34 | 369.3 / 212.6 | 1,106.0 / 618.0 |
| Q08 | count | 311.3 | **147.8** | 760 | 731 | 4.94 | **290.5** / 156.9 | 1,653.0 / 1,017.0 |
| Q09 | count | **326.1** | **129.0** | 585 | 554 | 8.05 | 541.8 / 479.8 | 1,258.0 / 944.0 |
| Q10 | count | **326.1** | **112.3** | 245 | 215 | 2.25 | 540.4 / 210.1 | 2,983.0 / 2,217.0 |
| Q11 | count | **263.0** | **137.6** | 450 | 420 | 8.10 | 544.1 / 425.9 | 7,049.0 / 5,844.0 |
| Q12 | count | **464.2** | **186.7** | 1,114 | 1,084 | 11.79 | 690.3 / 362.9 | 4,738.0 / 3,295.0 |
| Q14 | count | **291.4** | **169.2** | 686 | 656 | 8.84 | 545.1 / 464.6 | 6,357.0 / 5,808.0 |
| Q15 | count | **387.0** | **321.5** | 686 | 656 | 8.84 | 450.3 / 395.0 | 6,145.0 / 5,572.0 |
| Q16 | count | **211.0** | **53.3** | 150 | 120 | 0.27 | 306.9 / 128.0 | 547.0 / 346.0 |
| Q17 | count | 287.2 | 131.7 | 210 | 180 | 0.46 | **224.1** / **129.8** | 921.0 / 737.0 |
| Q18 | count | 245.3 | **90.9** | 210 | 180 | 0.64 | **224.1** / 153.0 | 1,508.0 / 993.0 |
| Q19 | count | **294.7** | **105.6** | 263 | 235 | 6.14 | 565.3 / 369.3 | 568.0 / 486.0 |
| Q20 | count | **238.4** | **104.0** | 210 | 180 | 0.64 | 423.8 / 144.2 | 1,169.0 / 990.0 |
| Q21 | count | 213.2 | **63.9** | 150 | 120 | 0.27 | **204.3** / 121.0 | 387.0 / 328.0 |
| Q25 | count | 250.0 | **100.9** | 210 | 180 | 0.64 | **230.2** / 139.6 | 1,360.0 / 1,118.0 |
| Q26 | count | **478.4** | **196.1** | 1,221 | 1,190 | 15.12 | 3,450.6 / 3,390.2 | 9,261.0 / 8,824.0 |
| Q27 | count | **352.6** | **173.9** | 732 | 702 | 3.22 | 3,370.7 / 3,177.6 | 7,543.0 / 7,210.0 |
| Q28 | count | 431.5 | **268.0** | 390 | 360 | 1.33 | **295.1** / 285.6 | 1,137.0 / 578.0 |
| Q29 | count | 446.3 | **134.1** | 506 | 477 | 4.79 | **205.9** / 317.4 | 1,060.0 / 724.0 |
| Q30 | count | **196.0** | **45.1** | 90 | 60 | 0.32 | 210.9 / 118.7 | 2,153.0 / 1,282.0 |
| Q31 | count | **234.1** | **112.4** | 210 | 180 | 0.61 | 356.6 / 136.9 | 1,130.0 / 893.0 |
| Q32 | count | 331.4 | 151.3 | 760 | 732 | 4.88 | **232.2** / **141.8** | 3,008.0 / 2,265.0 |
| Q54 | group_by | **268.4** | **111.2** | 327 | 297 | 4.27 | 369.0 / 174.2 | 605.0 / 512.0 |
| Q55 | group_by | **231.8** | **98.0** | 210 | 180 | 0.53 | 307.3 / 137.5 | 658.0 / 289.0 |
| Q56 | group_by | **234.1** | **107.6** | 300 | 270 | 3.32 | 265.0 / 149.8 | 835.0 / 475.0 |
| Q57 | group_by | 225.0 | **126.0** | 327 | 297 | 4.27 | **223.1** / 208.9 | 850.0 / 653.0 |
| Q58 | group_by | **240.6** | **86.9** | 210 | 180 | 0.53 | 388.7 / 156.2 | 1,011.0 / 569.0 |
| Q60 | group_by | 231.9 | **107.7** | 328 | 298 | 4.21 | **231.0** / 141.1 | 915.0 / 639.0 |
| Q61 | group_by | **185.8** | **54.4** | 90 | 60 | 0.32 | 1,426.8 / 1,277.5 | 1,566.0 / 1,253.0 |
| Q62 | group_by | **256.3** | **113.5** | 300 | 270 | 3.32 | 1,334.6 / 1,279.7 | 1,363.0 / 993.0 |
| Q63 | group_by | **348.5** | **135.4** | 449 | 420 | 8.10 | 1,512.6 / 1,452.6 | 7,078.0 / 5,955.0 |
| Q64 | group_by | **280.8** | **133.4** | 506 | 477 | 4.79 | 1,424.9 / 1,391.6 | 2,169.0 / 1,590.0 |
| Q65 | group_by | **192.6** | **66.2** | 90 | 60 | 0.32 | 1,396.7 / 1,280.8 | 1,313.0 / 1,238.0 |
| Q66 | group_by | **222.0** | **102.3** | 210 | 180 | 0.61 | 408.2 / 187.7 | 619.0 / 381.0 |
| Q67 | group_by | 305.9 | **129.7** | 326 | 298 | 4.21 | **273.7** / 193.2 | 994.0 / 810.0 |
| Q68 | recent_ordered | **434.5** | **142.1** | 47 | 17 | 2.14 | 1,616.0 / 1,381.9 | 1,509.0 / 951.0 |
| Q69 | recent_ordered | **756.5** | **276.8** | 83 | 53 | 19.50 | 1,496.0 / 1,411.7 | 1,812.0 / 1,219.0 |
| Q70 | recent_ordered | **481.7** | **299.8** | 72 | 43 | 16.68 | 1,472.6 / 1,368.7 | 1,146.0 / 789.0 |
| Q71 | recent_ordered | **446.9** | **225.2** | 55 | 25 | 10.44 | 1,568.4 / 1,500.6 | 5,840.0 / 4,575.0 |
| Q72 | recent_ordered | **419.3** | **181.6** | 45 | 16 | 8.13 | 1,462.4 / 1,377.7 | 1,373.0 / 765.0 |
| Q73 | recent_ordered | **574.7** | **175.7** | 64 | 34 | 15.27 | 1,399.8 / 1,304.4 | 703.0 / 359.0 |
| Q74 | recent_ordered | **404.5** | **230.0** | 56 | 27 | 15.07 | 1,421.3 / 1,370.1 | 1,226.0 / 772.0 |
| Q75 | recent_ordered | **407.9** | **228.2** | 72 | 42 | 16.05 | 1,417.2 / 1,355.1 | 1,675.0 / 1,103.0 |
| Q76 | recent_unordered | **338.8** | **102.2** | 13 | 12 | 1.31 | 431.4 / 210.4 | 839.0 / 419.0 |
| Q77 | recent_unordered | **336.8** | **101.5** | 21 | 20 | 0.72 | 419.8 / 368.4 | 1,042.0 / 547.0 |
| Q78 | recent_unordered | **225.4** | **83.4** | 11 | 10 | 0.56 | 299.2 / 226.6 | 552.0 / 293.0 |
| Q79 | recent_unordered | **321.2** | **98.0** | 16 | 15 | 0.43 | 492.2 / 410.0 | 4,327.0 / 3,424.0 |
| Q80 | recent_unordered | **282.6** | **97.6** | 10 | 9 | 0.57 | 359.4 / 161.3 | 642.0 / 307.0 |
| Q81 | recent_unordered | **146.7** | **32.2** | 4 | 3 | 0.69 | 243.6 / 158.7 | 670.0 / 311.0 |
| Q82 | recent_unordered | **217.1** | **87.2** | 10 | 9 | 0.34 | 335.4 / 171.9 | 590.0 / 327.0 |
| Q83 | recent_unordered | **220.3** | **92.6** | 16 | 15 | 0.57 | 339.1 / 207.7 | 829.0 / 425.0 |
