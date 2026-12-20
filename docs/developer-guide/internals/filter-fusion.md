# Filters in block programs (prototype handover)

This page explains a prototype that runs a filter as the last stage of a fused block program. It
is written for someone picking the work up: it starts from the problem, explains the pieces of
the executor it builds on, and ends with what is measured, what is not, and what to do next.
Read [Execution](execution.md), in particular its Block Fusion section, alongside it.

## The problem

[#13507](https://github.com/vortex-data/vortex/pull/13507) noticed that appending a filtered
primitive array to a `PrimitiveBuilder` copied every selected value twice:

1. The filter kernel gathered the selected values into a **new temporary buffer**.
2. `append_to_builder` copied that buffer into the builder's own values.

The PR stops execution at `Filter(Primitive)` and gathers the selected values straight into the
builder with `PrimitiveBuilder::append_filtered`, so each value is written once. That removes the
temporary of `k` selected rows.

It leaves a larger copy when the filter's child is encoded. If no filter kernel or reduce rule
claims the filter, the child is decoded first, **all `N` rows of it**, into a full-length buffer,
and only then filtered:

| Path                       | Writes                                                        |
| -------------------------- | ------------------------------------------------------------- |
| Before #13507              | decode `N` rows to memory, filter `k` rows to memory, copy `k` |
| #13507                     | decode `N` rows to memory, gather `k` rows into the builder    |
| This prototype             | decode one block into L1 scratch, gather `k` rows into the builder |

The full-length intermediate costs a write and a read of `N` values. Block fusion exists to avoid
exactly that kind of intermediate, so the question was whether a filter can join a fused chain.

## Background: block programs

A *block program* (`vortex-array/src/block/`) decodes an encoded array 1024 rows at a time:

- A **source** (`BlockSource`) emits a leaf's values one block at a time, into a scratch block
  that stays in L1. A canonical primitive array is a source that lends slices of its buffer;
  encodings such as BitPacked implement `VTable::block_source` to unpack a block.
- Each **op** (`BlockOp`) is one parent encoding's transform of a block, such as FoR adding its
  reference. Ops run in turn on the same block, in place when they keep the width.
- The program writes each finished block to its output, a new buffer of `N` rows.

The executor builds programs on its own. When a parent asks for its child as a *spine*
(`ExecutionStep::ExecuteSpine`) and both are primitive and of one length, the executor fuses them:
on the way back up the stack it starts a program from the leaf, pushes the op of each spine parent
(`FusedChain::push`), and drives it once no parent above can extend it (`try_fuse` in
`vortex-array/src/executor/mod.rs`).

The rule that matters here: **every op writes exactly the rows it reads**. `spine_can_fuse`
requires a parent and child of one length, and the program sizes everything by `N`. A filter
changes the length, so it could not be an op.

## The idea: the filter is the program's last stage

Instead of making the filter an op in the middle of the chain, the prototype makes it the
**sink** at the end. Every op still sees whole blocks at their own row positions. Once the last op
has written a block, which is still in scratch, the block's slice of the mask compacts it straight
into the output. The output can be a new buffer of `k` rows, or a builder's own values.

### Why not an op that shortens its block?

The first proposal was to let a filter op shrink a block to its selected rows, and have the ops
after it run over the shorter length. Ops after a filter would then see compacted rows, and many
ops depend on row positions:

- FoR with per-chunk references picks the reference by row (`AddReferences`, which reads
  `Block::start`).
- Patches are applied by row (`BlockPatches::apply`), in ALP, BitPacked and `Patched`.
- EliasFano's `MergeLower` keeps a cursor into its upper bits from block to block.
- Validity is a window over the source's mask at `start..start + n` (`BlockValidity`).

Each of these would have to carry a row map, or declare that it ignores positions. In practice the
filter is the root of the chain anyway: a filter that sits under another encoding is usually
pushed further down by reduce rules. So a last stage gets the memory savings without changing the
op contract. If an expensive position-free op ever appears above a cheap filter, the sink could
hand the block's selection to that last op instead.

## What the prototype changes

### `BlockProgram`: a sink target (`block/program.rs`)

`run_blocks` gains `Target::Sink`, a callback that receives each finished block's first row and
bytes. With a sink, the last op writes to scratch, not to an output buffer, so every op can run
in place. Fusion traces show this as `block_op ... in_place ... scratch0 -> scratch0`.

`run_filtered_into::<T>(mask, out)` drives the program with a sink that, for each block:

1. counts the block's selected rows with `BitBuffer::count_range`;
2. copies the whole block if all rows are selected, skips it if none are, and otherwise calls
   `vortex_buffer::filter::append_filtered` with the block's bitmap slice, the same SIMD and
   compaction strategies that #13507 uses;
3. appends to `out`, a `BufferMut<T>` the caller owns.

Validity is computed for all `N` rows as usual and then filtered by the mask (`filter_mask`).
`run_filtered` wraps this to produce a new `PrimitiveArray` of `k` rows.

### The executor: when a filter is above a chain or a leaf (`executor/mod.rs`)

Two situations hand a program to the filter:

- **A chain stops under a filter.** In `try_fuse`, when no parent above can extend the chain and
  the frame on the top of the stack is a filter over this slot (`filter_above`), the chain is
  driven filtered in place of the filter, and the filter's frame is popped
  (`drive_under_filter`).
- **A leaf sits directly under a filter** (`fuse_leaf_under_filter`). The filter has no op, so
  before this change no program started. Now a non-canonical leaf of more than two blocks with a
  `block_source` starts a program with **no ops**, and the filter is its only stage. A canonical
  child is left to the filter, which gathers from its buffer directly.

Both run in step 2c of the executor loop, after the filter's execute-parent kernels were probed
against the child (step 2a) and after reduce rules ran. So a filter kernel such as BitPacked's
chunked filter, or a pushdown rule such as FoR's, still wins whenever it applies. The prototype
only changes what happens when they decline.

### Builders: a filter at the root sinks into the builder (`arrays/filter/append.rs`)

`append_filter_to_builder` now calls `execute_until_or_sink`, which threads an optional
`FilterSink` through the executor. If the chain is driven under the filter at the **root** of that
execution, the sink takes the `FusedChain` instead: `BuilderSink` runs it with
`drive_filtered_into` straight into `PrimitiveBuilder`'s values (`append_with`), then appends the
validity. If no chain forms, the #13507 path still applies: execution stops at
`Filter(Primitive)` and gathers into the builder.

## How to see it

Fusion traces (`test_harness::fusion::fusion_trace`) print a filtered drive as

```text
drive filtered ops=1 len=3000 selected=680 into=builder
```

where `into` is `buffer` for a new array and `builder` for the sink. These tests show each case:

- `block::executor_tests::filter_runs_as_the_last_stage_of_a_chain`: a chain under a filter.
- `block::executor_tests::filtered_chain_keeps_the_validity_of_its_rows`: validity edited by an
  op, and a block with nothing selected.
- `block::executor_tests::appended_filter_runs_its_chain_into_the_builder`: the builder sink,
  after values already in the builder.
- `block::executor_tests::leaf_under_a_filter_runs_the_filter_alone`: a program with no ops.
- `vortex-fastlanes` `block::tests::filter_over_blocked_widths_unpacks_into_scratch`: a real
  encoding.

## Which encodings reach it today

Only arrays whose filter is **not** claimed by a kernel or rule benefit. Probing FastLanes:

| Array under the filter          | What happens                                                    |
| ------------------------------- | --------------------------------------------------------------- |
| BitPacked, global width         | BitPacked's filter kernel (`filter_chunked`) runs. Unchanged.     |
| BitPacked, per-chunk widths     | The kernel declines; **new path**, zero-op program.              |
| FoR (global) over anything      | FoR's reduce rule pushes the filter below it. Unchanged.         |
| FoR (per-chunk) over BitPacked  | No `block_source` for per-chunk references; FoR decodes all rows. Unchanged. |

So most real data already avoids the full-length buffer, through `filter_chunked`. Two gaps
remain, and they are the most useful next steps:

1. **Per-chunk-reference FoR has no block source.** Giving `for_block_source` a per-chunk variant
   (its `AddReferences` op already exists) would send `Filter(FoR(BitPacked))` with per-chunk
   references down the new path.
2. **A pushed-down filter still copies into the builder.** For `Filter(BitPacked)` with a global
   width, `filter_chunked` returns a new buffer of `k` rows that `append_to_builder` then copies.
   An append variant of `filter_chunked` that writes into a caller's `BufferMut` would remove that
   copy, independently of block programs.

## Benchmark

`zz_filter_fusion_probe` is a throwaway divan benchmark, not part of the branch, over 65,536 `u32`
rows bit-packed with per-chunk widths of 8 to 10 bits, at four densities of random selection.
`old_execute` decodes every row and then filters, as the executor did before; `pr_append` decodes
every row and appends `Filter(Primitive)` with #13507's gather. Fastest of 100 samples, on the
cloud machine that wrote the prototype:

| Selected | `old_execute` | `pr_append` | `new_execute` | `new_append` |
| -------- | ------------- | ----------- | ------------- | ------------ |
| 1%       | 8.69 µs       | 8.46 µs     | 8.54 µs       | 8.64 µs      |
| 10%      | 10.87 µs      | 11.19 µs    | 11.34 µs      | 11.56 µs     |
| 50%      | 14.31 µs      | 14.17 µs    | 10.99 µs      | 11.15 µs     |
| 90%      | 14.32 µs      | 14.17 µs    | 13.04 µs      | 12.77 µs     |

How to read it:

- At 50% and 90% the new path is 10–23% faster. That is the full-length buffer it no longer
  writes and reads back.
- At 1% and 10% there is no gain. Every block is still decoded, and decoding dominates;
  compaction is cheap at low density. Skipping unselected blocks (see below) is what would help
  here.
- 65,536 `u32` values are 256 KiB, which fits in L2, so the intermediate never reaches DRAM.
  Larger arrays should gain more; this has not been measured.

Per the repository's benchmark rules, a benchmark that lands with this work should be opened as
its own pull request first.

## Open questions

- **Skipping unselected blocks.** The sink skips compaction of a block with nothing selected, but
  the source still decodes it and the ops still run, because `BlockSource::fill` must be called
  on consecutive ranges and some ops (EliasFano) keep state from block to block. A `skip(rows)`
  hook on sources, and a statement in the op contract about skipped blocks, would let sparse masks
  avoid most decoding.
- **Sparse masks.** Each block uses the mask's bitmap. A mask with cached indices or slices could
  hand each block its share of those instead, as `MaskValues::selection` does for whole buffers.
  Below some density, gathering from the encoded data, as BitPacked's `decode_indices` does, beats
  decoding whole blocks, so a density threshold may be needed when more encodings reach the path.
- **Extension types in builders.** The builder sink handles primitive dtypes only. A filtered
  chain of an extension type stored as a primitive is driven into a new array and then appended.
- **Executor surface.** `execute_until_or_sink` threads one optional sink through
  `execute_until`. The sink only fires when the filter is the root of that execution, so a nested
  execution started by a kernel cannot take it.
