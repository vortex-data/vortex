# Versioning and compatibility

Vortex's file compatibility guarantees let applications upgrade their readers and writers
independently. The companion pages explain the configuration and the reasoning behind the design:

- [Using editions](versioning/using-editions.md) explains how to configure writers for older readers
  and diagnose compatibility errors.
- [Versioning design](versioning/design.md) explains how encodings and wire formats evolve, with a
  worked example and the invariants that preserve compatibility.
- [Compatibility matrix](versioning/compatibility.md) summarizes the combinations of writer version,
  edition, wire format, and reader version.
- [Edition registry](versioning/editions.md) lists the permitted wire IDs and minimum versions for
  each edition.
- [Designing wire contracts](versioning/wire-contracts.md) explains how to design a format so that
  later versions can extend it without older readers misreading their output.
- [Data type families and array wire IDs](versioning/array-wire-ids.md) explains how patches use
  separate wire contracts while sharing one in-memory encoding.

An array's _encoding_ describes its in-memory representation, whereas its _wire format_ defines how
to interpret its serialized metadata, buffers, and children. A _wire ID_ identifies that contract.
An array plugin maps between the two representations, so a reader can reconstruct the data using a
different in-memory encoding from the writer's.

Vortex guarantees **backward compatibility** for its frozen wire formats: newer library versions
retain the code needed to decode them. As a result, applications can upgrade their readers without
rewriting existing files. Writers targeting older readers, however, must use wire formats those
readers understand.

An _edition_ names the wire formats that a writer is allowed to use for arrays and
[other serialized components](versioning/editions.md#component-checks). Once an edition is
[_frozen_](versioning/editions.md#freezing-an-edition), that set and its reader requirements stay
fixed. The first frozen edition is `core2025.05.0`, supported from version `0.36.0` of the Vortex
Rust library.

This guarantee concerns file compatibility. The library's programming interfaces, however, follow
[Rust's semantic versioning rules](https://doc.rust-lang.org/cargo/reference/semver.html), so an API
change can require application changes even when existing files remain readable.

## Writing for older readers

Consider two applications. A service writes files using Vortex `0.85.0`, while a query engine reads
them using Vortex `0.84.0`. These numbers identify the Rust library versions used by each
application.

The service
[selects `core2026.08.0` for writing](versioning/using-editions.md#writer-configuration). That
edition's recorded minimum reader version is `0.84.0`, so the query engine meets the version
requirement. With the required implementations registered, it can read valid files successfully
written within that edition's restrictions.

Edition selection constrains the serialized output, but the service still uses Vortex `0.85.0`'s
compression code and in-memory array encodings. That code can choose different compression schemes
or use different array data structures, provided each serialized component uses a permitted wire ID
and obeys its contract. The query engine can then decode the output into the encodings supported by
Vortex `0.84.0`. The [decimal example](versioning/design.md#example-decimal-children) shows how one
in-memory encoding can serialize to two wire formats.

If the service instead selects `core2026.08.3`, the edition permits additional wire IDs and records
a minimum of `0.85.0`, so the query engine running `0.84.0` is no longer guaranteed to read every
file the service can produce. However, it can still read a particular file if it has implementations
for all the wire IDs that file uses. The recorded minimum covers every wire ID in the edition,
including those that a particular file does not use.

## Compatibility requirements

**A successful write with edition checks enabled uses only permitted wire IDs.** A reader with
implementations for all those IDs can read the output. The reader must also understand the enclosing
[file format](file-format.md).

To rely on a frozen edition's guarantee, the application must meet its
[minimum library version](versioning/using-editions.md#reader-versions) and register the required
implementations, including any optional plugins. An independent plugin can have its own versions and
compatibility policy, so upgrading Vortex alone does not install it.

However, edition selection does not guarantee that every input or custom writing strategy can
produce a permitted file. An array's encoding can require a wire representation that the edition
forbids, or a custom strategy can choose an unsupported layout. The
[write fails](versioning/using-editions.md#write-errors) when its serialized output violates the
selection.

[Draft editions](versioning/editions.md#draft-editions) have no frozen compatibility guarantee,
and their members can change or be removed. Two drafts never freeze.
[PREVIEW](versioning/editions.md#preview) holds formats with settled wire contracts awaiting
adoption into `core`. [UNSTABLE](versioning/editions.md#unstable) accepts experimental formats,
including those from plugins. Their wire contracts can change under existing IDs, so readers need
matching implementations. Custom wire formats written with edition checks disabled also fall
outside the guarantee.

## Upgrades

The default Vortex session selects the newest frozen `core` edition, so a library upgrade can change
the default output permissions. To keep serving older readers, explicitly select an edition whose
requirements those readers meet. Change that selection when the readers can support the additional
wire formats.

Selecting an older edition restricts what the application writes, but it does not restrict which
wire IDs the reader's registered plugins can decode.

```{toctree}
---
maxdepth: 1
hidden: true
---

versioning/using-editions
versioning/design
versioning/compatibility
versioning/editions
versioning/wire-contracts
versioning/array-wire-ids
```
