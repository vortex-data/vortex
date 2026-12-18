# List benchmark

A synthetic benchmark of list columns. Each table isolates one shape of list data, and each
query isolates one shape of read, so a change to how lists are stored or scanned shows where it
helps and where it costs.

## Tables

Every table has `id` (the row number), `pos` (`id / n_rows`), `k` (uniform in `0..1000`,
independent of row order) and a list column `v`. Row counts are at scale factor 1 and scale
linearly: pass `--opt scale-factor=<f>`. `--opt tables=a,b` restricts the suite to some tables.

| Table        | Rows       | `v`                                   | Lengths                                  |
| ------------ | ---------- | ------------------------------------- | ---------------------------------------- |
| `short`      | 10,000,000 | `list<i64>`                           | about 8                                  |
| `fixed_long` | 25,000     | `list<i32>`, 1% null elements         | exactly 4,096                            |
| `vectors`    | 100,000    | `list<f32>`, incompressible           | exactly 768                              |
| `heavy_tail` | 5,000,000  | `list<i64>`                           | about 3; 1 in 5,000 holds 10,000-100,000 |
| `structs`    | 1,000,000  | `list<struct>` holding `list<struct>` | about 30, each with about 2 nested       |
| `strings`    | 5,000,000  | `list<utf8>`                          | about 5                                  |
| `sparse`     | 10,000,000 | `list<i64>`, 60% null, 30% empty      | about 20 when not empty                  |
| `deep`       | 500,000    | `list<list<list<i32>>>`               | about 4, 5 and 6 per level               |
| `events`     | 300,000    | `list<struct>`, see below             | about 10                                 |
| `docs`       | 200,000    | `list<utf8>` of 100 to 700 bytes      | about 8                                  |
| `multi_vec`  | 50,000     | `list<list<f32>>`, incompressible     | about 6 vectors of exactly 256           |

An element of `events.v` is `{ts, point {x, y}, tags list<utf8>, children list<{id, scores
list<f32>}>}`: two sibling lists under a struct under a list, one of them two more levels deep.

## Queries

A query's number is `100 * table index + shape`, with tables in the order above.

| Shape | Query                                                  | Reads                        |
| ----- | ------------------------------------------------------ | ---------------------------- |
| 0     | `SELECT v`                                             | everything                   |
| 1     | `SELECT v WHERE pos >= 0.50 AND pos < 0.51`            | a contiguous 1% of rows      |
| 2     | `SELECT v WHERE id = <n>`                              | one row                      |
| 3-5   | `SELECT v WHERE k = 7`, `k < 10`, `k < 100`            | a scattered 0.1%, 1% and 10% |
| 6     | `SELECT SUM(array_length(v))`                          | lengths only                 |
| 7     | `SELECT SUM(array_length(v)) WHERE k < 10`             | lengths of scattered rows    |
| 8     | `SELECT COUNT(*) WHERE v IS NULL`                      | validity only                |
| 9     | `SELECT v LIMIT 10`                                    | the first rows               |
| 10    | `SELECT id WHERE array_length(v) > 50`                 | a filter on lengths          |
| 20-21 | `SUM(LIST_SUM(v))`, over all rows and over 1% of them  | an aggregate over elements   |
| 30-31 | `unnest(v)['name']`, `unnest(v)['weight']` (`structs`) | one field of the elements    |
| 32    | `unnest(v)` grouped (`short`, `strings`)               | scattered rows, unnested     |
| 40-43 | `ts`, `tags`, `children.scores`, `point.x` (`events`)  | one leaf of a nested element |

The generator is deterministic: rows come in fixed batches, each from its own seed. Parquet uses
Zstd level 3.
