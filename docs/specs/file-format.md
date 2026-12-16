# File format

:::{important}
The Vortex file format's stability guarantee starts with version `0.36.0` of the Vortex Rust crates
and edition `core2025.05.0`. Later versions of those crates retain read support for the components
in frozen editions.
[Versioning](/specs/versioning) explains the guarantee and the requirements for draft and custom
components.
:::

:::{seealso}
The majority of the complexity of the Vortex file format is encapsulated in [Vortex Layouts](/concepts/layouts).
Unless you are interested in the specific byte layout of the file, you are probably looking for that documentation!
:::

Recall that [Vortex Layouts](/concepts/layouts) provide a mechanism to efficiently query large serialized Vortex
arrays. The _Vortex File Format_ is designed to provide a container for these serialized arrays, as well as footer
definition that allows efficiently querying the layout.

Other considerations for the Vortex file format include:

* File compatibility. Editions constrain which serialized components a writer can use. A writer
  built with newer Vortex crates can target an older edition that its intended readers support.
* Fine-grained encryption.
* Efficient access for both local disk and cloud storage.
* Minimal overhead reading few columns or rows from wide or long arrays.

## File Specification

The Vortex file format has a very small definition, with much of the complexity encapsulated
in [Vortex Layouts](/concepts/layouts).

```
<4 bytes>  magic number 'VTXF'
...        segments of binary data, optionally with inter-segment padding
...        postscript data
<2 bytes>  u16 version tag
<2 bytes>  u16 postscript length
<4 bytes>  magic number 'VTXF'
```

The file format begins and ends with the 4-byte magic number `VTXF`.
Immediately prior to the trailing magic number are two 16-bit integers: the version tag and the length of the postscript.

Notably, this minimal notion of a Vortex file effectively includes only the byte ranges, alignment, encryption, and compression
configurations for other pieces of metadata.

![Minimal Vortex File](vortex_file_format_minimal.svg)

## Postscript

The postscript contains the locations of:

1. a `dtype` segment representing the top-level logical data type (i.e., schema)
2. a `layout` segment containing the root `Layout`
3. a `statistics` segment containing file-level per-field statistics (e.g., minima and maxima of each field/column, for whole-file pruning)
4. a `footer` segment containing a dictionary-encoded _segment map_, and other shared configuration such as compression and encryption schemes
5. up to 16 user-defined `metadata` segments, each identified by a unique, non-empty UTF-8 key of at most 64 bytes

The postscript carries a locator (offset, length, and alignment) for each metadata segment that is
present; a file written without user metadata (and any file predating this feature) carries none.
Readers do not load the opaque metadata values by default. Opt-in metadata reads resolve each
locator separately, allowing values outside the initial file-tail read to be fetched without reading
the intervening file contents.

:::{literalinclude} ../../vortex-file/flatbuffers/vortex-file/footer.fbs
:start-after: [postscript]
:end-before: [postscript]
:::

### Reserved Metadata: Field IDs (`vortex:field_ids`)

Table formats such as Apache Iceberg and Delta Lake identify columns across schema evolutions
using stable integer field IDs rather than column names. Vortex standardizes an optional
postscript metadata segment under the reserved key `vortex:field_ids` so all engines can read and
write field IDs in one canonical format without modifying `DType` or breaking `DType` DAG
deduplication.

The `vortex:field_ids` payload assigns an optional little-endian `i32` field ID to each container
slot of the file's root `DType` in depth-first pre-order:

* `Struct`: for each field `i`, emit one slot for field `i`, then recurse into field `i`'s dtype.
* `List` / `FixedSizeList`: emit one slot for the element, then recurse into the element dtype.
* `Map`: emit one slot for the key and recurse into the key dtype, then emit one slot for the
  value and recurse into the value dtype.
* `Union`: for each variant `i`, emit one slot for variant `i`, then recurse into variant `i`'s
  dtype.
* `Extension`: recurse into its storage dtype (emitting no slot for the extension wrapper itself).
* Leaf dtypes emit zero slots.

Binary layout (little-endian):

```text
Offset   Size               Field
0        1                  version: u8 = 1
1        1                  flags: u8
                              bit 0 (0x01): has_validity_bitmap (0 = all slots present)
                              bits 1..7: reserved (must be 0)
2        4                  slot_count: u32, must equal the root DType's container slot count
6        bitmap_len         validity_bitmap: [u8; ceil(slot_count / 8)] iff flags & 0x01 != 0
                              bit i (LSB-first) is 1 iff slot i has a field ID;
                              unused trailing padding bits must be 0
6 + bm   4 * slot_count     ids: [i32; slot_count] (0 when the corresponding validity bit is 0)
```

All present field IDs must be globally unique within the file. Writers omit the `vortex:field_ids`
segment when no field IDs are configured, and readers that do not need field IDs ignore it.

## Data Type

Both viewed arrays and viewed layouts require an external `DType` to instantiate them. This helps us to avoid
redundancy in the serialized format since it is very common for a child array or layout to inherit or infer its data
type from the parent type.

The root `DType` segment is a flat buffer serialized `DType` object. See [DType Format](/specs/dtype-format) for more
information.

:::{note}
Unlike many columnar formats, the `DType` of a Vortex file is not required to be a `StructDType`. It is perfectly
valid to store a `Float64` array, a `Boolean` array, or any other root data type.
:::

## Footer

The footer is a flat buffer serialized `Footer` object. This object contains all the information required to
load the root `Layout` object into a usable `LayoutReader`.
For example, it contains the locations, compression schemes, encryption schemes, and required alignment of all segments in the file.

:::{literalinclude} ../../vortex-file/flatbuffers/vortex-file/footer.fbs
:start-after: [footer]
:end-before: [footer]
:::

The footer is separated from the Data Type such that large schemas can be omitted from the file if they can be
shared or fetched from an external source.

## Reified File Example

Since Vortex files are largely self-describing, many mainstays of other columnar file formats (e.g., whether or not to
have row groups) are decided by the **writer**, rather than being a rigid part of the specification. To build intuition,
consider an example Vortex file with two non-nullable columns, "A" of type i32, and "B" of type UTF-8. Using the defaults
as of June 2025, it might look as follows.

![Reified Vortex File](vortex_file_format.svg)

## Backward Compatibility

Later Vortex library versions retain read support for frozen formats, beginning with the formats in
`core2025.05.0`, supported from version `0.36.0`. The reader must retain the required component
implementations, including optional plugins. See [Versioning](versioning.md) for the guarantee and
its boundaries.

## Forward Compatibility

Newer writers can already produce files for older readers by
[selecting editions](versioning/using-editions.md) whose formats those readers support. That allows
applications to upgrade independently while continuing to exchange files in supported formats.

Reading a newly introduced format with an older reader is a separate capability. A proposed approach
embeds WebAssembly decoding logic for new encodings and layouts in the file. An older reader with
the required execution support could then interpret them without a native implementation. This
approach is not implemented and is not part of the edition compatibility guarantee.
