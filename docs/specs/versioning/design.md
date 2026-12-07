# Versioning design

Applications that share files can use different library versions and upgrade at different times. As
new library releases improve compression and in-memory data structures, they must continue to read
existing files and write files for applications that have not upgraded.

Vortex separates in-memory array encodings and compression code from the wire formats stored in
files. As a result, these implementations can change while retaining wire formats that existing
readers understand. The [versioning overview](../versioning.md) describes the compatibility
guarantee.

## Versions and formats

An array's in-memory and serialized representations have separate contracts. The terms below
distinguish those representations, the code that converts between them, and the permissions that
control what a writer can produce:

```{list-table}
:header-rows: 1
:class: versioning-terms

* - Term
  - Meaning
* - **Encoding**
  - An array's in-memory representation, including its buffers and child arrays.
* - **Wire format**
  - The contract for interpreting serialized data: valid data types, metadata, buffers, children,
    and their meaning.
* - **Wire ID**
  - The identifier for a wire contract. Once frozen, that contract cannot change under the same ID.
* - **Array plugin**
  - Code that serializes an in-memory encoding and deserializes one or more wire formats into
    arrays.
* - **Edition**
  - A named set of permitted component wire IDs, against which writers check their output.
* - **Library version**
  - A release of the implementations: encodings, plugins, compression algorithms, readers, and
    writers.
```

For example, a newer library can improve how it compresses a dictionary's values while keeping the
same dictionary wire format. Similarly, it can change its internal array fields while retaining code
to read old files. Only a change to what a reader must understand requires a new serialized
contract.

The file container has a separate [version tag](../file-format.md#file-specification) that describes
the enclosing format. Component wire IDs, on the other hand, describe the arrays and other
structures within that container, so those components can evolve independently.

## Serialization

In Vortex, compression produces an encoded array in memory. The default compressor chooses among
_compression schemes_, each of which changes the representation while preserving values, data types,
and nulls. An array can contain buffers and other arrays, called _children_. A dictionary array, for
example, has a child for its values and another for the codes that refer to those values. Each child
can use its own encoding.

### Array plugin conversions

An array plugin provides the code to serialize an in-memory array and read serialized data back into
an array. A plugin can support several wire formats. Support grows by adding wire IDs, while the
rules for frozen IDs stay fixed and readers retain the code needed to read them.

When writing an array, Vortex finds its serializer using the array's in-memory encoding ID. The
serializer chooses a wire format and returns that format's wire ID, metadata, buffers, and child
arrays. It can construct different metadata, buffers, or children from those in the input array to
meet the chosen format's requirements. The library can therefore change its in-memory array data
structures while continuing to serialize data according to the same wire format. Each returned child
is then serialized through its own plugin.

When reading, however, Vortex finds the deserializer using the wire ID stored in the file. As it
constructs an in-memory array, the deserializer must check that the metadata, buffers, data types,
and children satisfy the rules for that ID. It can arrange the buffers and children differently in
memory, or return an array whose encoding ID differs from the plugin's own in-memory ID. **A plugin
can therefore read several wire formats into the same in-memory array type.**

These operations do not upgrade or downgrade the file. A reader can use an array implementation
added after the file was written, but the file's contents and wire IDs remain unchanged. Similarly,
a writer can use its current array implementation to serialize data in a wire format introduced by
an earlier library release. Neither operation requires a separate in-memory array type for each wire
format. Both must preserve values, data types, and nulls, although the array's structure in memory
can change when it is serialized and read back.

An application can opt out of a particular conversion during reading by
[registering another plugin for the same wire ID](../../developer-guide/internals/session.md#registering-plugins).
That plugin must read the same serialized data correctly, but it can construct a different encoding
in memory. This gives the application control over how the data is represented without changing the
file or the rules for interpreting it.

For example, the ALP wire format stores exceptional values, called patches, inside the ALP array.
With experimental `Patched` support enabled, the registered plugin constructs a `Patched` parent
that holds those patches and an ALP child that has none. In contrast, the standard ALP plugin keeps
the patches inside the ALP array in memory. Registering the standard plugin opts out of that change
to the array structure, while still reading the same stored data under the same wire ID.

## Example: decimal children

The decimal-byte-parts encoding initially stored each value in one signed integer child, so values
had to fit in 64 bits. Adding up to three unsigned children extended the encoding to values that
require 128 or 256 bits. The updated array type supports both single-child and multi-child arrays,
while its plugin continues to read and write the v1 wire format. Arrays with multiple children use
the additional v2 wire format.[^decimal-availability]

```{figure} ../../_static/versioning-flow.svg
:alt: Before multi-child support, the decimal array held one signed child and read and wrote v1. After the change, the array supports one to four children and 128-bit and 256-bit values. Its plugin writes v1 for one child and v2 for multiple children, and reads both wire formats into the updated array type.
:target: ../../_static/versioning-flow.svg
:figclass: versioning-diagram

The rows compare the implementations before and after multi-child support was added. The vertical
arrow marks that implementation change, while the horizontal arrows show writing and reading.
V1 stores one child, and v2 requires at least one lower part alongside the most significant
part. Each child is itself a serialized array with its own wire ID.
```

For a single-child array, the serializer reuses the child and writes v1 metadata without
recompression. In contrast, an array with several children uses v2, even if its values are small
enough to fit in one child, because combining the parts requires re-encoding that the serializer
does not perform.

The array type's in-memory ID is `vortex.decimal_byte_parts.v2` for both shapes. Since the
serializer can return a different wire ID, the writer must check the returned ID against the target
editions.

Both wire formats deserialize into the same in-memory array type. However, the reader must still
validate the contract identified by the stored ID: `vortex.decimal_byte_parts` requires exactly one
signed integer child. Support for multiple children under v2 does not make them valid under v1.

## Format selection

A serializer must choose the oldest supported writable format that preserves the array's
representation without recompression. A plugin can adapt metadata, buffers, or children to fit an
older format. Formats retained only for reading, however, are not candidates for writing.

The decoder for the chosen wire ID defines the order, dtype, length, and layout of its children.
A serializer can fill a child position with an array already nested anywhere in the input or
build one that fits. The complete wire node must decode to the same logical array.

## Write normalization

Previously, the flat writer failed on a forbidden wire ID. It now retries from the source array,
trying a rewrite before execution.

For example, `Widen(Dict(...))` used to fail when an edition allowed `vortex.dict` and
`vortex.decimal` but forbade `vortex.widen`. The retry can move `Widen` into the dictionary's value
table and keep the codes.

Older Decimal arrays could store a narrow buffer at a wider logical precision. The legacy
`vortex.decimal` format records the buffer width separately from the logical dtype, so it can
carry a narrow Decimal leaf's buffer and its validity in one wire node.

```text
In memory       Widen(Dict(codes, Decimal(validity)))
After rewrite   Dict(codes, Widen(Decimal(validity)))
On wire         vortex.dict(codes, vortex.decimal(validity))
```

If the validity needs normalization, the writer finds it by following the in-memory slots from
`Widen` to `Decimal` to the validity array. It replaces that slot and rebuilds the arrays along the
path. The serializer runs again because its metadata can depend on the children it writes.

## Write and read checks

Choosing a wire format and permitting it are separate steps. On writing, the selected editions
restrict which IDs the serializers may return, including those of every child. On reading, however,
edition selection does not restrict the input. Instead, the reader needs registered implementations
for the stored IDs, and those implementations must validate the corresponding contracts.

```{figure} ../../_static/versioning-checks.svg
:alt: Writers select plugins by in-memory IDs, serialize arrays and children, and check all returned IDs against edition permissions. Readers select plugins by stored wire IDs, validate each contract, and construct in-memory arrays. Forbidden IDs, unknown IDs, and invalid data cause errors.
:target: ../../_static/versioning-checks.svg
:figclass: versioning-diagram

The diagram groups related checks, which can occur at several points during writing and reading.
It assumes that edition enforcement is enabled, unknown IDs are rejected, and the enclosing file
format is supported. The [compatibility decision tree](compatibility.md#compatibility-checks)
includes serializer availability and the other conditions needed to read or write a file.
```

A missing reader implementation causes an [unknown-ID error](using-editions.md#unknown-ids), whereas
data that violates a known contract causes a validation error. Neither case becomes valid merely
because the reader supports another wire format for the same encoding.

## Children and other components

Suppose the decimal serializer selects the v1 wire ID, but its integer child's serializer returns an
ID that the target edition forbids. Checking only the decimal ID accepts output that the intended
reader cannot decode, so the writer must check every child recursively.

The same requirement extends beyond arrays. A file also describes its layout, logical types, and
stored summaries used for pruning. Editions cover each of these component kinds:

| Kind        | What its wire ID identifies                             |
| ----------- | ------------------------------------------------------- |
| `array`     | An array's serialized representation                    |
| `layout`    | A node in the file's layout tree                        |
| `dtype`     | An extension dtype, which defines a custom logical type |
| `aggregate` | An aggregate function stored in a zone map              |

A _zone map_ stores summaries for a group of rows, such as its minimum and maximum. Readers use
those summaries to skip groups that cannot match a filter. Their aggregate definitions need stable
meaning just as array formats do. The [component checks](editions.md#component-checks) describe the
writing rules for each kind.

The kind and ID together identify a contract. For example, the array and layout named
`vortex.chunked` are separate components, so supporting one does not imply support for the other.

## Editions

Applications need a way to select compatible output without maintaining their own inventory of every
component. A frozen edition gives that inventory a stable name and records a library version that
supports all its members. New formats require a later edition, leaving the earlier target available
to writers targeting older versions.

An _edition family_ groups editions for related components. Membership is cumulative within a
family: each later edition includes all earlier members.

The `core` family covers the default writer's formats, while optional features have independent
families. A writer can select one `core` edition and one `tensor` edition, for example, and use the
union of their permitted components. This avoids tying a change in an optional feature to a change
in the application's core target. However, the reader must satisfy both selections' requirements.

Each family names an _origin_, the project that supplies its implementations. A frozen edition's
minimum version refers to that origin. For `core`, it is the Vortex Rust library. Independent
plugins can use their own release numbers, so there is no single version comparison that covers
every possible combination. Versions must meet the minimum for each origin, and the implementations
must be registered in the reader.

An edition declaration supplies permissions, so registering it does not add the implementations
needed to read or write its wire formats. See
[Writer configuration](using-editions.md#writer-configuration) for how to register and select
editions.

The [compatibility matrix](compatibility.md) shows the combinations of writer version, edition, wire
format, and reader version.

## Compatibility invariants

1. **A frozen wire contract is immutable.** Its valid data types, metadata, buffers, children,
   options, and meanings stay fixed, so a reader-visible extension requires a new ID.
2. **Compression, serialization, and reading preserve meaning.** Each serializer produces a valid
   instance of its chosen contract, and each reader enforces that exact contract. All three
   operations preserve values, data types, nulls, and the meaning of other components.
3. **Readers preserve backward compatibility.** Later implementations retain read support for frozen
   formats, including those writers no longer choose. Edition selection does not restrict what a
   reader can read.
4. **Frozen edition records are immutable.** Membership, origin, and recorded minimum stay fixed.
   Later editions include all earlier members within their family, while selecting editions from
   multiple families permits the union of their members.
5. **Edition enforcement covers the whole output.** Every serialized component must be permitted,
   including children and nested dependencies, so compressor declarations alone are insufficient.
6. **Recorded reader requirements are sound.** Each recorded origin version supplies readers for
   every member of the edition, but applications must register those implementations to use them.

The `core` editions frozen before these rules were checked have known exceptions. The recorded
minimum of `core2025.06.0` was corrected once, from `0.40.0` to `0.42.0`. Some files that the
current writer produces under earlier frozen `core` editions cannot be read identically by the
recorded minimum version:

- Writer-side wire-format incompatibilities under `core2025.*`: FSST's 3-buffer format, RunEnd over
  `utf8`, BitPacked's `patch_chunk_offsets` child, narrow DecimalByteParts MSP storage, Pco format
  v4, Zstd null-skipping lengths, and Struct validity-child ordering.
- Old-reader Arrow-export and canonicalization bugs: timezone-aware timestamps (`0.36.0`, `0.42.0`),
  `i256` decimals and sparse `utf8` (`0.36.0`), and `keys_sorted` metadata dropped during Arrow
  export (`0.85.0` for `core2026.08.2`/`core2026.08.3`).

`vortex-test/compat-gen/accepted-edition-failures.json` lists the grandfathered exceptions, and the
compatibility check fails if a new one appears or a listed one starts passing.

Together, these rules establish the relationship:

```text
IDs used by the file ⊆ IDs permitted by the editions ⊆ IDs supported by the reader
```

The IDs here include their component kinds. With valid serialized data, correct implementations, and
support for the enclosing file format, the reader can interpret the output.

This read guarantee is separate from a writer's ability to produce suitable output. A writer must
retain the behavior needed for the target editions it supports, but it does not need to retain every
historical writing implementation.

## New formats

A new format starts in a draft edition so it can be tested before its origin commits to reading it
indefinitely. Drafts have no recorded minimum version or frozen guarantee, and their members can
change or be removed. A format intended for `core` can progress to `preview` for broader testing,
then to `core` for default use. Promotion preserves its wire ID and interpretation. The
[registry instructions](editions.md#format-testing-and-promotion) cover promotion, freezing, and
recording the minimum version. Before a format is promoted, its contract should follow the
[wire contract guidelines](wire-contracts.md) so later versions can extend it safely.

## Compression

The default BtrBlocks compressor uses only the schemes whose output it can write. A wire ID is
allowed when the session registers it, the enabled editions permit it, and the compressor's preset
does not exclude it. For example, the CUDA preset excludes some v2 IDs. The compressor excludes a
scheme if any wire ID that the scheme declares is not allowed. Child arrays go through the same
compressor. The writer checks every serialized ID, including the IDs chosen for children.

A scheme can have variants that write different wire IDs. The compressor picks the variant from the
allowed wire IDs, so callers do not choose it directly. For example, the decimal scheme uses its v2
variant, which splits values too wide for one 64-bit child into several children, only when
`vortex.decimal_byte_parts.v2` is allowed. Otherwise its v1 variant constructs only single-child
arrays, and values too wide for one child remain in the standard uncompressed decimal
representation. The v2 variant also writes the v1 ID for arrays that fit the v1 format, so allowing
only the v2 ID excludes the scheme. No frozen edition permits `vortex.decimal_byte_parts.v2`, so a
writer that enforces editions writes multi-child decimal arrays only when a selected draft edition
permits it.

[^decimal-availability]:
    Enable `preview2026.11.0` to write the multi-child format. See the
    [compression section](#compression) for how the default compressor selects a format.
