// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(
    clippy::use_debug,
    reason = "example output favors a quick debug print over a formatted display"
)]
//! A simple `value -> rows` reverse index over any column, demonstrating [`vortex_layout`]'s
//! `vortex.indexed` layout [`IndexVTable`] contract with a minimal concrete index kind.
//!
//! This is deliberately narrow: it supports only equality (`column == literal`), answered exactly
//! via a sorted `key -> postings` table, the same shape as the indexed layout's own test-only
//! `exact_value` index but generalized to any dtype instead of being fixed to `Utf8`. It exists as
//! a worked, non-test example of a concrete index kind for the `vortex.indexed` layout prototype
//! described in [vortex-data/vortex#9024](https://github.com/vortex-data/vortex/issues/9024).
//!
//! Run it with:
//!
//! ```ignore
//! cargo run -p vortex-layout --example reverse_index
//! ```

use std::num::NonZeroU32;
use std::sync::Arc;

use roaring::RoaringBitmap;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::StructFields;
use vortex_array::memory::BufferAllocatorRef;
use vortex_array::memory::MemorySessionExt;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::search_sorted::SearchSorted;
use vortex_array::search_sorted::SearchSortedArray;
use vortex_array::search_sorted::SearchSortedSide;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBufferMut;
use vortex_edition::Edition;
use vortex_edition::EditionDeclaration;
use vortex_edition::EditionId;
use vortex_edition::EditionMember;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::lit;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_io::session::RuntimeSession;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::indexed::INDEXED_LAYOUT_ID;
use vortex_layout::layouts::indexed::IndexBuilder;
use vortex_layout::layouts::indexed::IndexConfig;
use vortex_layout::layouts::indexed::IndexExactness;
use vortex_layout::layouts::indexed::IndexId;
use vortex_layout::layouts::indexed::IndexQueryPlan;
use vortex_layout::layouts::indexed::IndexSessionExt;
use vortex_layout::layouts::indexed::IndexVTable;
use vortex_layout::layouts::indexed::IndexVTableRef;
use vortex_layout::layouts::indexed::IndexedStrategy;
use vortex_layout::layouts::indexed::RowLocator;
use vortex_layout::layouts::repartition::RepartitionStrategy;
use vortex_layout::layouts::repartition::RepartitionWriterOptions;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;

#[cfg(test)]
mod pruning_tests;
#[cfg(test)]
mod tests;

/// Stable registry id of this index kind.
pub const REVERSE_INDEX_ID: &str = "vortex.idx.reverse_index";

const KEY_FIELD: &str = "key";
const POSTINGS_FIELD: &str = "postings";

/// A value -> rows reverse index over a single column of any dtype.
///
/// One row per distinct value, sorted by key, with a roaring posting list of the rows holding it.
/// Sorting the key column gives it a useful zone map, so a probe decodes only the index chunks that
/// can hold its key, and each of those at most once however many values are looked up. Equality is answered exactly: [`IndexVTable::plan`] only claims
/// `column == literal`, so the probe's mask is the answer, not just a filter to re-check.
#[derive(Debug)]
pub struct ReverseIndex;

impl ReverseIndex {
    /// A shared handle to this index kind, ready to register into an
    /// [`IndexSession`](vortex_layout::layouts::indexed::IndexSession).
    pub fn new_ref() -> IndexVTableRef {
        IndexVTableRef::new(Self)
    }
}

/// A run of index entries: sorted, distinct, non-null keys and the rows holding each.
pub struct Entries {
    keys: ArrayRef,
    postings: Vec<RoaringBitmap>,
}

impl IndexVTable for ReverseIndex {
    type Options = ();
    type Builder = Builder;
    /// The value whose rows are wanted.
    type Query = Scalar;
    type Chunk = Entries;

    fn id(&self) -> IndexId {
        static ID: CachedId = CachedId::new(REVERSE_INDEX_ID);
        *ID
    }

    fn serialize_options(&self, _options: &()) -> Vec<u8> {
        vec![]
    }

    fn deserialize_options(&self, _options: &[u8]) -> VortexResult<()> {
        Ok(())
    }

    fn index_dtype(&self, dtype: &DType, _options: &()) -> Option<DType> {
        // Every other dtype decodes to a `Scalar` and has a canonical `ArrayBuilder`; `Union` and
        // `Variant` do not yet, so decline rather than panic building their key column.
        if matches!(dtype, DType::Union(..) | DType::Variant(_)) {
            return None;
        }
        Some(DType::Struct(
            index_fields(dtype.as_nonnullable()),
            NonNullable,
        ))
    }

    fn builder(
        &self,
        dtype: &DType,
        _options: &(),
        _data_block_len: Option<u64>,
        session: &VortexSession,
    ) -> VortexResult<Builder> {
        Ok(Builder {
            dtype: dtype.clone(),
            postings: HashMap::new(),
            allocator: session.allocator(),
        })
    }

    fn plan(
        &self,
        expr: &BoundExpression,
        dtype: &DType,
        index_dtype: &DType,
        _options: &(),
    ) -> VortexResult<Option<IndexQueryPlan<Scalar>>> {
        // Only `<column> == <literal>`.
        if !expr.is::<Compare>() {
            return Ok(None);
        }
        let options = expr.as_::<Compare>();
        if options.operator() != CompareOperator::Eq {
            return Ok(None);
        }
        if !expr.child(0).is_root() || !expr.child(1).is::<Literal>() {
            return Ok(None);
        }

        let target = expr.child(1).as_::<Literal>();
        if !target.dtype().eq_ignore_nullability(dtype) {
            // Binding rejects mismatched dtypes for ordinary comparisons, but exempts `Extension`
            // dtypes from that check; decline rather than guess at cross-type equality.
            return Ok(None);
        }
        if target.is_null() {
            // Null literal: `column == NULL` never matches under normal equality, and this index
            // does not model that, so decline rather than claim it incorrectly.
            return Ok(None);
        }
        // The index looks up the bits of a value, so it only answers total-order equality. A
        // float comparison in a mode where `-0.0 = +0.0` or where `NaN` values are equal declines.
        if !options
            .compare_mode()
            .agrees_with_total_order(CompareOperator::Eq, dtype, Some(target))
        {
            return Ok(None);
        }
        let target = target.clone();

        Ok(Some(IndexQueryPlan {
            exactness: IndexExactness::Exact,
            filter: eq(col(KEY_FIELD), lit(target.clone())).bind(index_dtype)?,
            query: target,
        }))
    }

    fn encode(
        &self,
        chunk: &Entries,
        _options: &(),
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let mut lists = Vec::with_capacity(chunk.postings.len());
        for bitmap in &chunk.postings {
            let mut buffer = Vec::with_capacity(bitmap.serialized_size());
            bitmap
                .serialize_into(&mut buffer)
                .map_err(|err| vortex_err!("Failed to serialize postings: {err}"))?;
            lists.push(buffer);
        }

        Ok(StructArray::try_new_with_dtype(
            vec![
                chunk.keys.clone(),
                VarBinViewArray::from_iter_bin(lists).into_array(),
            ],
            index_fields(chunk.keys.dtype().clone()),
            chunk.keys.len(),
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn decode(
        &self,
        chunk: ArrayRef,
        _options: &(),
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Entries> {
        let entries = chunk.execute::<StructArray>(ctx)?;
        let lists = entries
            .unmasked_field_by_name(POSTINGS_FIELD)?
            .clone()
            .execute::<VarBinViewArray>(ctx)?;
        let postings = (0..lists.len())
            .map(|idx| {
                RoaringBitmap::deserialize_from(lists.bytes_at(idx).as_slice())
                    .map_err(|err| vortex_err!("Failed to deserialize postings: {err}"))
            })
            .collect::<VortexResult<_>>()?;
        Ok(Entries {
            keys: entries
                .unmasked_field_by_name(KEY_FIELD)?
                .clone()
                .execute::<Canonical>(ctx)?
                .into_array(),
            postings,
        })
    }

    fn resolve(
        &self,
        target: &Scalar,
        chunks: &[Arc<Entries>],
        _data_row_count: u64,
        _options: &(),
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<RowLocator> {
        // Keys are unique and sorted across the partition, so at most one chunk holds the target.
        for chunk in chunks {
            if let Some(idx) = SearchSortedArray::new(&chunk.keys, ctx)
                .search_sorted(target, SearchSortedSide::Left)?
                .to_found()
            {
                return Ok(RowLocator::Rows(chunk.postings[idx].clone()));
            }
        }
        Ok(RowLocator::empty_rows())
    }
}

fn index_fields(key_dtype: DType) -> StructFields {
    let names: FieldNames = vec![KEY_FIELD, POSTINGS_FIELD].into();
    StructFields::new(names, vec![key_dtype, DType::Binary(NonNullable)])
}

pub struct Builder {
    dtype: DType,
    /// Deduplicated by scalar equality; sorted into key order in `finish`, which is what gives
    /// the key column a useful zone map.
    postings: HashMap<Scalar, RoaringBitmap>,
    allocator: BufferAllocatorRef,
}

impl IndexBuilder for Builder {
    type Options = ();
    type Chunk = Entries;

    fn push(
        &mut self,
        chunk: &ArrayRef,
        row_offset: u64,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        for idx in 0..chunk.len() {
            let value = chunk.execute_scalar(idx, ctx)?;
            if value.is_null() {
                continue;
            }
            self.postings
                .entry(value)
                .or_default()
                .insert(u32::try_from(row_offset + idx as u64)?);
        }
        Ok(())
    }

    fn finish(self) -> VortexResult<Option<(Vec<Entries>, ())>> {
        let Builder {
            dtype,
            postings,
            allocator,
        } = self;

        let mut entries: Vec<(Scalar, RoaringBitmap)> = postings.into_iter().collect();
        entries.sort_by(|(a, _), (b, _)| {
            a.partial_cmp(b)
                .vortex_expect("keys were all decoded from the same column, so they share a dtype")
        });

        let key_dtype = dtype.as_nonnullable();
        let mut keys = builder_with_capacity_in(&key_dtype, entries.len(), &allocator);
        let mut bitmaps = Vec::with_capacity(entries.len());
        for (key, bitmap) in entries {
            // Keys are never null (`push` skips them), but may carry the source column's nullable
            // dtype; the key column itself is non-nullable, so normalize before appending.
            keys.append_scalar(&key.cast(&key_dtype)?)?;
            bitmaps.push(bitmap);
        }

        Ok(Some((
            vec![Entries {
                keys: keys.finish(),
                postings: bitmaps,
            }],
            (),
        )))
    }

    fn buffered_bytes(&self) -> u64 {
        self.postings
            .values()
            .map(|bitmap| bitmap.serialized_size() as u64)
            .sum()
    }
}

/// `20` repeats at rows 1 and 9; nothing else does, and `999` never appears.
const VALUES: [i32; 12] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 20, 100, 110];
const VALUE_FIELD: &str = "value";

/// The array/layout encodings this example needs to write.
///
/// The default Vortex file writer only permits array/layout ids covered by the session's enabled
/// editions, but those first-party declarations live in the `vortex` facade crate, which this
/// example deliberately does not depend on (see the module doc comment). Declaring and enabling a
/// tiny edition here is the local equivalent.
const DEMO_EDITION: EditionId = EditionId::new("vortex-layout-reverse-index-example", 2026, 1, 0);

static DEMO_EDITION_DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: DEMO_EDITION,
        immutable: true,
        min_library_version: None,
    },
    added: &[
        EditionMember::array(&"vortex.struct"),
        EditionMember::array(&"vortex.primitive"),
        // The index child's postings column is serialized roaring bitmaps, written as varbinview.
        EditionMember::array(&"vortex.varbinview"),
        EditionMember::layout(&"vortex.struct"),
        EditionMember::layout(&"vortex.chunked"),
        EditionMember::layout(&"vortex.flat"),
        EditionMember::layout(&INDEXED_LAYOUT_ID),
    ],
};

/// A session knowing the `vortex.indexed` layout and the reverse index.
fn demo_session() -> VortexResult<VortexSession> {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with::<EditionSession>();
    session
        .register_edition(&DEMO_EDITION_DECLARATION)
        .map_err(|err| vortex_err!("{err}"))?;
    session
        .enable_edition(DEMO_EDITION)
        .map_err(|err| vortex_err!("{err}"))?;
    session.indexes().register(ReverseIndex::new_ref());
    Ok(session)
}

/// A write strategy that attaches a [`ReverseIndex`] to the `value` field, chunked into blocks of
/// 4 rows so the 12-row demo column spans three blocks.
fn demo_write_strategy(session: &VortexSession) -> Arc<dyn LayoutStrategy> {
    const ROW_BLOCK_SIZE: NonZeroU32 = NonZeroU32::new(4).unwrap();
    const BLOCK_LEN: usize = ROW_BLOCK_SIZE.get() as usize;
    let data = RepartitionStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: BLOCK_LEN,
            block_size_target: None,
            canonicalize: false,
        },
    );
    let indexed = IndexedStrategy::new(
        data,
        FlatLayoutStrategy::default(),
        vec![IndexConfig::with_defaults(ReverseIndex::new_ref())],
    )
    .with_data_block_len(BLOCK_LEN as u64);

    WriteStrategyBuilder::from_session(session)
        .with_row_block_size(ROW_BLOCK_SIZE)
        .with_field_writer(FieldPath::from_name(VALUE_FIELD), Arc::new(indexed))
        .build()
}

#[tokio::main]
async fn main() -> VortexResult<()> {
    let session = demo_session()?;

    let values: PrimitiveArray = VALUES.into_iter().collect();
    let column =
        StructArray::from_fields([(VALUE_FIELD, values.into_array())].as_slice())?.into_array();

    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .with_strategy(demo_write_strategy(&session))
        .write(&mut bytes, column.to_array_stream())
        .await?;
    let bytes = bytes.freeze();

    let file = session.open_options().open_buffer(bytes)?;
    let filter = eq(col(VALUE_FIELD), lit(20)).bind(file.dtype())?;
    let result = file
        .scan()?
        .with_filter(filter)
        .into_array_stream()?
        .read_all()
        .await?;

    let mut ctx = file.session().create_execution_ctx();
    let matches = result
        .execute::<StructArray>(&mut ctx)?
        .unmasked_field_by_name(VALUE_FIELD)?
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;

    println!(
        "rows matching value == 20, answered by the {REVERSE_INDEX_ID} index: {:?}",
        matches.as_slice::<i32>()
    );
    Ok(())
}
