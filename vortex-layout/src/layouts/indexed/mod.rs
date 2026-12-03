// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A prototype of the `vortex.indexed` layout proposed in
//! [vortex-data/vortex#9024](https://github.com/vortex-data/vortex/issues/9024).
//!
//! A `vortex.indexed` layout wraps a data layout with zero or more *locating indexes* held as
//! auxiliary children. Writers build indexes through the pluggable [`IndexVTable`] registry while
//! streaming; readers probe those indexes to prune (or outright answer) filter predicates, and
//! fall back to a plain scan of the data child whenever an index is missing, unknown, or has no
//! claim on the expression.
//!
//! Indexes are optional at every stage. A builder that finds nothing worth keeping declines once
//! the stream is drained — see [`IndexBuilder::finish`] — and if every builder declines, no wrapper
//! is written at all and the file carries the plain data layout.
//!
//! # Shape
//!
//! ```text
//! vortex.indexed
//! ├── child 0: data      Transparent("data")
//! ├── child 1: index #0  Auxiliary("index:<id>")
//! └── child n: index #n  Auxiliary("index:<id>")
//! ```
//!
//! Index content is written through an ordinary layout strategy, so it is chunked, zone-mapped,
//! and compressed by the same machinery as data. Probing an index prunes the index child's chunks
//! through the generic reader, so a sorted key column's zone map narrows the probe to a handful of
//! chunks, and each surviving chunk is decoded at most once per reader, however many expressions
//! probe it.
//!
//! # Serialization
//!
//! An indexed layout is serialized in three layers, each with one place that defines it:
//!
//! - **The layout's own metadata**, the [`IndexedMetadata`] protobuf behind a version byte: one
//!   spec per index child, recording the kind's id, its options blob, the index child's dtype and
//!   its partitioning. Pinned by the `indexed.metadata` goldenfile.
//! - **Each kind's options and content**, defined by the kind's [`IndexVTable`] and nothing else:
//!   `serialize_options`/`deserialize_options`, the schema `index_dtype`, and `encode`/`decode`
//!   between the kind's chunks and rows of that schema. Builders hand the writer chunks, never
//!   bytes. `test_harness::check_roundtrip` checks a kind's pairs without writing a layout.
//! - **The index child's layout**, which is whatever layout strategy the writer chose, serialized
//!   like any other layout. Any layout is allowed, so long as its dtype is the spec's.
//!
//! The dtype is what ties the layers together, and it is checked at every boundary: the writer
//! rejects an encoded chunk that differs from the kind's declared dtype, deserializing rejects an
//! index child that differs from its spec's dtype, and a reader skips an index whose spec's dtype
//! the kind no longer declares, so a kind can change its schema without misreading old files.
//!
//! # Nesting
//!
//! Both child slots hold an ordinary [`LayoutRef`], so nesting is not special-cased anywhere in
//! this module — it falls out of every child being read and written through the generic
//! [`crate::LayoutReader`] and [`crate::LayoutStrategy`] traits:
//!
//! - **Data child.** Slot 0 can be any layout — chunked, zoned, struct, flat, or another
//!   `vortex.indexed` — since [`writer::IndexedStrategy`] writes it through a plain
//!   `Arc<dyn LayoutStrategy>` and `IndexedReader` reads it back through the generic
//!   reader trait rather than assuming a concrete kind. A data child that is itself wrapped in
//!   `vortex.indexed` prunes with its own indexes when the outer wrapper delegates a
//!   `pruning_evaluation`/`filter_evaluation` call to it, so a struct layout whose fields are
//!   independently indexed, or two stacked `vortex.indexed` layers with different index kinds,
//!   both work without this layout knowing about it.
//! - **Index child.** Index content is written through the same kind of `Arc<dyn LayoutStrategy>`
//!   and probed through the generic reader trait, so it too can be chunked, zone-mapped, or itself
//!   wrapped in `vortex.indexed`. Wrapping an index child in another index (for example, a small
//!   index over keys that point into a large posting list) prunes the probe the same way it would
//!   prune a plain data scan.
//! - **`vortex.indexed` as someone else's child.** Since it is an ordinary [`LayoutRef`], this
//!   layout is not restricted to the top of a file — it can equally be a struct field, one chunk
//!   of a chunked layout, or the child of any other layout that composes over children.
//!
//! The one thing that does not nest is the [`IndexSession`] registry itself: every level of
//! nesting is resolved against the same session passed down from the reader, so an index kind
//! unregistered at any level degrades to inert there, independent of the other levels.
//!
//! # What ships here
//!
//! The generic wrapper only: [`Indexed`], [`writer::IndexedStrategy`] and `IndexedReader`,
//! plus the [`IndexVTable`] contract that index kinds implement. Concrete kinds are registered into
//! an [`session::IndexSession`] — see the `reverse_index` example (`examples/reverse_index/`) for
//! a worked example, a minimal equality index over any column.

pub mod index;
mod plugin;
pub(crate) mod reader;
pub mod session;
#[cfg(any(test, feature = "_test-harness"))]
pub mod test_harness;
pub mod writer;

use std::sync::Arc;

use roaring::RoaringBitmap;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

pub use self::index::BuiltIndex;
pub use self::index::IndexBuilder;
pub use self::index::IndexExactness;
pub use self::index::IndexId;
pub use self::index::IndexQueryPlan;
pub use self::index::IndexVTable;
pub use self::index::IndexVTableRef;
pub use self::index::RowLocator;
pub use self::plugin::IndexedMetadata;
pub use self::session::IndexSession;
pub use self::session::IndexSessionExt;
pub use self::writer::IndexConfig;
pub use self::writer::IndexedStrategy;
use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::layout_children;
use crate::layout::ARC_HEADER_BYTES;
use crate::layouts::file_stats::StatisticsFootprint;
use crate::layouts::indexed::reader::IndexedReader;
use crate::segments::SegmentSource;

/// Registry id of this layout encoding.
pub const INDEXED_LAYOUT_ID: &str = "vortex.indexed";

/// Layout vtable for the `vortex.indexed` layout.
#[derive(Clone, Debug)]
pub struct Indexed;

/// How an index's rows are split into independently built and probed partitions.
///
/// Partition `p` covers data rows `p * partition_len .. (p + 1) * partition_len` (the last one
/// clipped to the data row count) and index-child rows `index_ends[p - 1] .. index_ends[p]`. Its
/// locators are local to the partition, so a probe restricted to one partition reads only that
/// partition's slice of the index child.
///
/// This is what lets an index's granularity differ from the data child's chunking, the same way a
/// zone map's `zone_len` does.
#[derive(Clone, Debug)]
pub struct IndexPartitioning {
    partition_len: u64,
    index_ends: Arc<[u64]>,
    declined: RoaringBitmap,
}

impl IndexPartitioning {
    /// Create a partitioning from each partition's exclusive end row in the index child, and the
    /// partitions whose builder declined.
    pub fn new(partition_len: u64, index_ends: Vec<u64>, declined: RoaringBitmap) -> Self {
        Self {
            partition_len,
            index_ends: index_ends.into(),
            declined,
        }
    }

    /// Rows of the data child covered by each partition, except possibly the last.
    pub fn partition_len(&self) -> u64 {
        self.partition_len
    }

    /// Each partition's exclusive end row in the index child.
    pub fn index_ends(&self) -> &[u64] {
        &self.index_ends
    }

    /// Partitions whose builder declined. They hold no index rows and never prune.
    pub fn declined(&self) -> &RoaringBitmap {
        &self.declined
    }

    fn validate(&self, id: IndexId, data_row_count: u64, index_row_count: u64) -> VortexResult<()> {
        vortex_ensure!(
            self.partition_len > 0,
            "Index {id} has a zero partition length"
        );
        let expected = data_row_count.div_ceil(self.partition_len);
        vortex_ensure!(
            self.index_ends.len() as u64 == expected,
            "Index {id} has {} partitions, expected {expected} for {data_row_count} rows at {} rows each",
            self.index_ends.len(),
            self.partition_len
        );
        vortex_ensure!(
            self.index_ends.is_sorted(),
            "Index {id} partition ends must be non-decreasing"
        );
        vortex_ensure!(
            self.index_ends.last().copied().unwrap_or(0) == index_row_count,
            "Index {id} partition ends do not cover its {index_row_count}-row child"
        );
        vortex_ensure!(
            self.declined.max().is_none_or(|p| u64::from(p) < expected),
            "Index {id} declines a partition past its last"
        );
        Ok(())
    }
}

/// One index attached to the data child.
#[derive(Clone, Debug)]
pub struct IndexSpec {
    id: IndexId,
    options: Arc<[u8]>,
    index_dtype: DType,
    /// `None` means a single partition covering the whole data child.
    partitioning: Option<IndexPartitioning>,
    /// The resolved kind, or `None` when it is not registered in this session. An unresolved spec
    /// is inert: its child is never probed and reads fall through to the data child.
    vtable: Option<IndexVTableRef>,
}

impl IndexSpec {
    /// Create a spec for an index that was just built by `vtable`.
    pub fn new(
        vtable: IndexVTableRef,
        options: Vec<u8>,
        index_dtype: DType,
        partitioning: Option<IndexPartitioning>,
    ) -> Self {
        Self {
            id: vtable.id(),
            options: options.into(),
            index_dtype,
            partitioning,
            vtable: Some(vtable),
        }
    }

    /// How this index is partitioned, or `None` for a single partition over the whole data child.
    pub fn partitioning(&self) -> Option<&IndexPartitioning> {
        self.partitioning.as_ref()
    }

    /// The registry id of this index's kind.
    pub fn id(&self) -> IndexId {
        self.id
    }

    /// The kind-defined, self-versioned options blob.
    pub fn options(&self) -> &[u8] {
        &self.options
    }

    /// The dtype of this index's layout child.
    pub fn index_dtype(&self) -> &DType {
        &self.index_dtype
    }

    /// The resolved kind, or `None` if it is not registered in this session.
    pub fn vtable(&self) -> Option<&IndexVTableRef> {
        self.vtable.as_ref()
    }
}

/// Layout-specific data for the [`IndexedLayout`].
///
/// Child 0 is the data, sharing this layout's dtype and row space. Children 1.. are index content,
/// one per entry in `IndexedData::indexes`.
#[derive(Clone, Debug)]
pub struct IndexedData {
    indexes: Arc<[IndexSpec]>,
}

impl std::fmt::Display for IndexedData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "indexes: [")?;
        for (idx, spec) in self.indexes.iter().enumerate() {
            if idx > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", spec.id)?;
        }
        write!(f, "]")
    }
}

/// A layout that attaches locating indexes to a data child.
pub type IndexedLayout = Layout<Indexed>;

impl IndexedLayout {
    /// Assemble an indexed layout from a data child and one layout child per index spec.
    pub fn try_new(
        data: LayoutRef,
        index_layouts: Vec<LayoutRef>,
        indexes: Vec<IndexSpec>,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            index_layouts.len() == indexes.len(),
            "IndexedLayout got {} index children for {} specs",
            index_layouts.len(),
            indexes.len()
        );
        for (layout, spec) in index_layouts.iter().zip(&indexes) {
            vortex_ensure!(
                layout.dtype() == &spec.index_dtype,
                "Index child dtype {} does not match spec dtype {} for {}",
                layout.dtype(),
                spec.index_dtype,
                spec.id
            );
            if let Some(partitioning) = &spec.partitioning {
                partitioning.validate(spec.id, data.row_count(), layout.row_count())?;
            }
        }

        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        let mut children = Vec::with_capacity(1 + index_layouts.len());
        children.push(data);
        children.extend(index_layouts);

        Ok(LayoutParts::new(
            Indexed,
            dtype,
            row_count,
            Vec::new(),
            layout_children(children),
            IndexedData {
                indexes: indexes.into(),
            },
        )
        .into_typed())
    }

    /// The indexes attached to the data child.
    pub fn indexes(&self) -> &Arc<[IndexSpec]> {
        &self.indexes
    }
}

impl IndexedData {
    /// Estimates the heap bytes of the index specs: their options, index dtypes, and
    /// partitionings. The serialized size of a declined-partition bitmap stands in for its heap
    /// size, and the shared index kind is not counted.
    pub(crate) fn index_specs_bytes<'a>(
        &'a self,
        footprint: &mut StatisticsFootprint<'a>,
    ) -> usize {
        self.indexes.iter().fold(
            ARC_HEADER_BYTES.saturating_add(size_of_val(self.indexes.as_ref())),
            |bytes, spec| {
                let partitioning_bytes = spec.partitioning.as_ref().map_or(0, |partitioning| {
                    ARC_HEADER_BYTES
                        .saturating_add(size_of_val(partitioning.index_ends.as_ref()))
                        .saturating_add(partitioning.declined.serialized_size())
                });
                bytes
                    .saturating_add(ARC_HEADER_BYTES)
                    .saturating_add(spec.options.len())
                    .saturating_add(footprint.add_dtype(&spec.index_dtype))
                    .saturating_add(partitioning_bytes)
            },
        )
    }
}

impl VTable for Indexed {
    type LayoutData = IndexedData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new(INDEXED_LAYOUT_ID);
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, slot: usize) -> VortexResult<DType> {
        match slot {
            0 => Ok(layout.dtype().clone()),
            _ => {
                let Some(spec) = layout.indexes.get(slot - 1) else {
                    vortex_bail!("Invalid child index: {}", slot);
                };
                Ok(spec.index_dtype.clone())
            }
        }
    }

    fn child_type(layout: &Layout<Self>, slot: usize) -> LayoutChildType {
        match slot {
            0 => LayoutChildType::Transparent("data".into()),
            _ => match layout.indexes.get(slot - 1) {
                Some(spec) => LayoutChildType::Auxiliary(format!("index:{}", spec.id).into()),
                None => vortex_panic!("Invalid child index: {}", slot),
            },
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(IndexedReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )?))
    }
}

#[cfg(test)]
mod tests;
