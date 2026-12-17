# `vx`

A small, helpful CLI tool for exploring and analyzing Vortex files.

* `browse`: Browse the structure of your Vortex file with a rich TUI
* `tree`: Print the encoding tree of a Vortex file
* `inspect`: Inspect Vortex file footer and metadata
* `convert`: Convert a Parquet file to a Vortex file
* `query`: Run a SQL query against a Vortex file and print JSON
* `segments`: Print the segment layout of a Vortex file as JSON

## Examples

Using the `tree` subcommand to print the encoding tree for a file:

```
$ vx tree ./vortex-bench/data/tpch/1/vortex_compressed/nation.vortex

root: vortex.struct(0x04)({n_nationkey=i64, n_name=utf8, n_regionkey=i64, n_comment=utf8?}, len=25) nbytes=3.04 kB (100.00%)
  metadata: StructMetadata { validity: NonNullable }
  n_nationkey: $vortex.primitive(0x03)(i64, len=25) nbytes=201 B (6.62%)
    metadata: PrimitiveMetadata { validity: NonNullable }
    buffer (align=8): 200 B
  n_name: $vortex.varbinview(0x06)(utf8, len=25) nbytes=461 B (15.18%)
    metadata: VarBinViewMetadata { validity: NonNullable, buffer_lens: [27] }
    views: $vortex.primitive(0x03)(u8, len=400) nbytes=401 B (13.20%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=1): 400 B
    bytes_0: $vortex.primitive(0x03)(u8, len=27) nbytes=28 B (0.92%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=1): 27 B
  n_regionkey: $vortex.dict(0x14)(i64, len=25) nbytes=83 B (2.73%)
    metadata: DictMetadata { codes_ptype: U8, values_len: 5 }
    values: $vortex.primitive(0x03)(i64, len=5) nbytes=41 B (1.35%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=8): 40 B
    codes: $vortex.primitive(0x03)(u8, len=25) nbytes=26 B (0.86%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=1): 25 B
  n_comment: $vortex.varbinview(0x06)(utf8?, len=25) nbytes=2.29 kB (75.44%)
    metadata: VarBinViewMetadata { validity: AllValid, buffer_lens: [1857] }
    views: $vortex.primitive(0x03)(u8, len=400) nbytes=401 B (13.20%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=1): 400 B
    bytes_0: $vortex.primitive(0x03)(u8, len=1857) nbytes=1.86 kB (61.18%)
      metadata: PrimitiveMetadata { validity: NonNullable }
      buffer (align=1): 1.86 kB
```

Opening an interactive TUI to browse the sample file:

```
vx browse ./vortex-bench/data/tpch/1/vortex_compressed/nation.vortex
```

`vx browse` also accepts HTTP and HTTPS URLs. Quote the URL if it contains query parameters.
The native browser downloads the entire file once to temporary storage, so layout inspection
and SQL queries see the same data. The temporary file is removed when you close the browser.

The layout browser shows each child's encoding, type, row count, and encoded data size, with
size bars and percentages relative to its parent. On wide terminals, a selection pane also
shows segment counts and bytes per row. The segment byte map highlights the selected child's
segments at their file offsets; gaps remain visible, and the map ends at the last data segment
(it excludes the footer). Shared segments are counted once in each subtree's size.

Use `↑`/`↓` or `j`/`k` to select, `Enter`/`→`/`l` to explore, and `←`/`h` to return to the
parent. Breadcrumbs show the current path. Press `/` to filter child names, `Esc` to clear the
filter, and `Tab` to switch between layouts, segments, and SQL queries (native builds).
Press `v` to preview rows of the current layout, including the file root. Use `Home` or `End`
to jump to either end, `[` or `]` to select a column, and `Esc` to return. Each read requests
up to 100 rows. Press `m` in the child list to compare the children's byte ranges on a shared
file-offset scale.

Press `z` for a treemap of the visible children. Tile area represents encoded data bytes and
color indicates data type. The selected tile shows its size and share of the parent in the
bottom border. A shared segment contributes to each child that references it, so the shares
can add up to more than 100%. Search and navigation work in all three views. Use `Enter` to
drill down, `←` to return to the parent, and `Esc` to switch back to the table.

On a zoned layout, select a statistics table to see its rows per zone and stored aggregates.

Dtypes use compact labels such as `ts[µs]?`, `list<i64>`, and `dec(38,2)`. A trailing `?`
means nullable; `tz` on a timestamp indicates a timezone, which is shown in full in the
selection pane along with the storage type. Nested types show their child types in that pane.

The Segments tab opens a navigable map with columns side by side and their segments stacked
below. Use `←`/`→` or `h`/`l` to move between columns, `↑`/`↓` or `j`/`k` to move between
segments, and `Enter` to open the referencing layout. Use `[` and `]` to choose among shared
references. From a layout, press `s` to see just its subtree's segments, then `Esc` for all
segments in the file. Press `m` to
switch to a table in physical file order; both views share selection and highlight the same
byte range. The selection pane shows exact offsets, row range, alignment, and preceding gap.
Shared segments appear once, with their additional references listed in the selection pane;
unreferenced segments have their own map column. `PageUp`/`PageDown` page and `Home`/`End`
jump to the first/last physical segment.

Inside a flat layout, the encoding tree shows each array's encoding, dtype, row count, and size.
Select an array with `↑`/`↓`, then press `v` or `Enter` to inspect its values; `t` or `Esc`
returns to the tree. This also works for child arrays such as dictionary codes and values.
Press `b` on an array to inspect its buffers by offset, hex bytes, and printable ASCII. Use
`[` or `]` to switch buffers, the arrow and page keys to scroll, and `Home` or `End` to jump.
The values table shows row numbers and typed columns, quotes strings, and marks nulls explicitly.
Use `PageUp`/`PageDown` and `Home`/`End` to browse rows, and `[`/`]` to select columns.
The selected cell has a wider preview below the table. Values are decoded and cached in pages
of 100 rows; individual previews are limited to 4,096 characters. Statistics arrays open in the
values view automatically and support the same navigation.

### Inspecting File Footer

The `inspect` subcommand allows you to examine the internal structure of a Vortex file at different levels:

```bash
# Inspect just the EOF marker (8 bytes at end of file)
vx inspect ./data/sample.vortex eof

# Inspect the postscript (includes EOF and postscript segments)
vx inspect ./data/sample.vortex postscript

# Inspect the full footer structure (default - includes all segments)
vx inspect ./data/sample.vortex footer

# Or simply run without specifying mode to get full footer info
vx inspect ./data/sample.vortex
```

Example output:
```
File: "./data/sample.vortex"
Size: 1048576 bytes

=== EOF Marker ===
Version: 1 (current: 1)
Postscript size: 256 bytes
Magic bytes: "VTXF" (VALID)

=== Postscript ===
  DType: offset=1047808, length=512, alignment=1
  Layout: offset=1048000, length=320, alignment=1
  Statistics: <not present>
  Footer: offset=1048320, length=256, alignment=1

=== Footer Segments ===
Total segments: 42
Total data size: 1047808 bytes

Segment details:
  [0] offset=0, length=4096, alignment=8
  [1] offset=4096, length=8192, alignment=8
  ...
```

### Converting Files

Convert a Parquet file to Vortex format:

```bash
# Basic conversion
vx convert input.parquet --out output.vortex

# With compression enabled
vx convert input.parquet --out output.vortex --compress
```

## Browser (WASM)

The WebAssembly TUI has the same Layout and Segments tabs. Drop a local file, use the file
picker, or paste an HTTP(S) URL. The browser loads the file into memory. Cross-origin downloads
require the server to allow browser access through CORS. Press `q` to close the file and
choose another. Resizing or zooming keeps your place.

### Quick start

```bash
# From the vortex-tui directory:
make serve
```

This builds the WASM package and starts a local server at `http://localhost:8000`.

Requires `wasm-pack` (`cargo install wasm-pack`).

### How it works

- **Native** builds use `crossterm` for terminal I/O and Tokio for
  async execution. The `native` feature (enabled by default) pulls in DataFusion, crossterm, and
  other native-only dependencies.
- **WASM** builds use [ratzilla](https://github.com/ratatui/ratzilla) (the official ratatui web
  backend) for rendering and `WasmRuntime` for async execution. Building with
  `--no-default-features` excludes all native-only dependencies. When embedding the TUI,
  keep the handle returned by `open_vortex_file(bytes)`. Call `draw()` after setup, after
  `resize()`, and when `key(event)` returns true. Call `free()` when closing the file.
- The Query tab (DataFusion SQL) is only available in native builds.

## Development

For a smaller development binary, use `cargo vx-small browse path/to/file.vortex`.
This opts into light optimization (`opt-level = 1`) and line-table debug symbols, retaining
debug assertions and file/line backtraces. Full variable and type information for debugger
inspection is omitted. The initial build takes longer because dependencies are optimized.

The equivalent build command is:

```bash
cargo --config 'profile.dev.opt-level=1' \
      --config 'profile.dev.debug="line-tables-only"' build -p vortex-tui
```

This also reduces the unwind table enough to avoid Apple's `__eh_frame section too large`
warning in the tested macOS build. Reducing debug symbols alone does not resolve that warning;
the optimization is needed as well. `cargo vx` and ordinary development builds retain their
existing settings.

TODO:

* [ ] `cat` to print a Vortex file as JSON to stdout
* [ ] `compress` to ingest JSON/CSV/other formats that are Arrow-compatible
