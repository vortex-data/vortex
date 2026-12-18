// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_channel::Receiver;
use async_channel::Sender;
use async_channel::bounded;
use async_trait::async_trait;
use futures::StreamExt;
use futures::future::join;
use futures::future::try_join_all;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListView;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListDataParts;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::matcher::Matcher;
use vortex_array::scalar::NumericOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::children::OwnedLayoutChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::list::ListLayout;
use crate::layouts::repartition::exact_size;
use crate::plan::physical::ListElementIndex;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStream;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Item carried on each child sub-stream: a sequenced, materialized chunk.
type ChildChunk = VortexResult<SequentialChunk>;

/// Strategy for writing list-typed arrays, with a fallback for non-list dtypes.
///
/// This is a *structural* writer that decomposes a list column into independent `elements`,
/// `offsets`, and (when nullable) `validity` sub-columns, each written through its own downstream
/// strategy, producing a single [`ListLayout`].
///
/// For list-typed input the strategy transposes the whole column stream into three sub-streams:
///  1. Each chunk is canonicalized to a [`ListArray`] (rebuilding a [`ListView`] via
///     [`list_from_list_view`] when necessary).
///  2. `offsets` are rebased to global `u64` positions (cumulative across chunks) so the single
///     `offsets` child indexes into the concatenated `elements` child.
///  3. `elements`, `offsets`, and `validity` are streamed to their child strategies concurrently.
///
/// For input whose dtype is not [`DType::List`], the stream is forwarded unchanged to the
/// configured `fallback` strategy.
///
/// [`ListArray`]: vortex_array::arrays::ListArray
#[derive(Clone)]
pub struct ListLayoutStrategy {
    elements: Arc<dyn LayoutStrategy>,
    offsets: Arc<dyn LayoutStrategy>,
    validity: Arc<dyn LayoutStrategy>,
    fallback: Arc<dyn LayoutStrategy>,
    index_spacing: u64,
}

/// How far apart the entries of a list's [`ListElementIndex`] are, by default.
///
/// A list's elements are written as one or more leaf columns, which the file writer cuts into
/// chunks of about this many uncompressed bytes by default. The writer adds an index entry
/// each time the largest of those columns (the "heaviest": the one with the most uncompressed
/// bytes) passes this many bytes, so an entry falls at about every chunk of that column. Each
/// entry costs about seven bytes.
pub const INDEX_SPACING_BYTES: u64 = 1 << 20;

impl Default for ListLayoutStrategy {
    /// Routes every child (elements, offsets, validity) and the non-list fallback through
    /// [`FlatLayoutStrategy`]. Override individual children with the `with_*` builder methods.
    fn default() -> Self {
        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        Self {
            elements: Arc::clone(&flat),
            offsets: Arc::clone(&flat),
            validity: Arc::clone(&flat),
            fallback: flat,
            index_spacing: INDEX_SPACING_BYTES,
        }
    }
}

impl ListLayoutStrategy {
    /// Gives the element index an entry about every `bytes` uncompressed bytes of the heaviest
    /// column beneath the list. The index always has its first and its last entry, and has
    /// only those when `bytes` is zero.
    pub fn with_element_index_spacing(mut self, bytes: u64) -> Self {
        self.index_spacing = bytes;
        self
    }

    /// Strategy for the `elements` child.
    pub fn with_elements(mut self, elements: Arc<dyn LayoutStrategy>) -> Self {
        self.elements = elements;
        self
    }

    /// Strategy for the `offsets` child.
    pub fn with_offsets(mut self, offsets: Arc<dyn LayoutStrategy>) -> Self {
        self.offsets = offsets;
        self
    }

    /// Strategy for the `validity` child (written only when the list is nullable).
    pub fn with_validity(mut self, validity: Arc<dyn LayoutStrategy>) -> Self {
        self.validity = validity;
        self
    }

    /// Strategy for non-list input, which is forwarded through this strategy unchanged.
    pub fn with_fallback(mut self, fallback: Arc<dyn LayoutStrategy>) -> Self {
        self.fallback = fallback;
        self
    }
}

#[async_trait]
impl LayoutStrategy for ListLayoutStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        mut stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        if !dtype.is_list() {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        // Empty nested element streams are valid below empty or all-null lists.
        // As in the flat writer, no input chunks require no child segments.
        let first_chunk = match stream.next().await {
            Some(chunk) => chunk?,
            None => {
                return Ok(ChunkedLayout::new(
                    0,
                    dtype,
                    OwnedLayoutChildren::layout_children(vec![]),
                )
                .into_layout());
            }
        };

        let is_nullable = dtype.is_nullable();
        let element_dtype = dtype
            .as_list_element_opt()
            .vortex_expect("DType is List")
            .as_ref()
            .clone();
        // Global (whole-column) offsets are cumulative and may exceed the input offset width,
        // so definsively widen.
        let offsets_dtype = DType::Primitive(PType::U64, Nullability::NonNullable);

        // One bounded sub-stream per child: elements, offsets, and (when nullable) validity.
        let (elements_tx, elements_rx) = bounded::<ChildChunk>(1);
        let (offsets_tx, offsets_rx) = bounded::<ChildChunk>(1);
        let (validity_tx, validity_rx) = if is_nullable {
            let (tx, rx) = bounded::<ChildChunk>(1);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        // Stored elements of null or absent lists are preserved physically while each child
        // stream carries its derived `Definedness` so downstream statistics track logical
        // reachability without copying or dropping elements.
        // Transpose the list column into its child sub-streams and rebase offsets to global
        // positions. Kept joined with the child writers below so producer errors surface rather
        // than being hidden as an early channel close.
        let fanout_fut = transpose_list_column(
            first_chunk,
            stream,
            session.clone(),
            elements_tx,
            offsets_tx,
            validity_tx,
            IndexEntries::new(self.index_spacing),
        );

        // Spawn a writer per child sub-stream, concurrently.
        let handle = session.handle();
        let mut child_specs: Vec<(DType, Arc<dyn LayoutStrategy>, Receiver<ChildChunk>)> = vec![
            (element_dtype, Arc::clone(&self.elements), elements_rx),
            (offsets_dtype, Arc::clone(&self.offsets), offsets_rx),
        ];
        if let Some(validity_rx) = validity_rx {
            child_specs.push((
                DType::Bool(Nullability::NonNullable),
                Arc::clone(&self.validity),
                validity_rx,
            ));
        }

        let layout_futures: Vec<_> = child_specs
            .into_iter()
            .map(|(child_dtype, strategy, rx)| {
                let child_stream = SequentialStreamAdapter::new(child_dtype, rx.boxed()).sendable();
                let child_eof = eof.split_off();
                let ctx = ctx.clone();
                let segment_sink = Arc::clone(&segment_sink);
                let session = session.clone();
                handle.spawn_nested(move |_| async move {
                    strategy
                        .write_stream(ctx, segment_sink, child_stream, child_eof, &session)
                        .await
                })
            })
            .collect();

        // A child writer that fails drops its stream, which fails the transpose too. Report the
        // child writer's error, which is the cause, ahead of the transpose's.
        let (fanout, layouts) = join(fanout_fut, try_join_all(layout_futures)).await;
        let layouts = layouts?;
        let index = fanout?;
        let mut layouts = layouts.into_iter();
        let elements_layout = layouts.next().vortex_expect("elements layout present");
        let offsets_layout = layouts.next().vortex_expect("offsets layout present");
        let validity_layout =
            is_nullable.then(|| layouts.next().vortex_expect("validity layout present"));

        Ok(ListLayout::try_new_indexed(
            dtype,
            elements_layout,
            offsets_layout,
            validity_layout,
            index,
        )?
        .into_layout())
    }
}

/// The entries of a [`ListElementIndex`], chosen as the offsets are written.
///
/// The rows of the heaviest column the elements are written as (see [`heaviest_column`]) are
/// laid on a grid, and at every grid point two lists get an entry: the first whose rows of
/// that column start at or after it, and the list before that one when it holds the point. So
/// the elements the index gives for a run of lists lie in the grid cells that hold the run's
/// rows of the column: they start less than one cell before them and end at most one cell
/// after.
///
/// A cell is a power of two of rows: the one whose bytes come nearest the bytes a column is
/// cut into chunks at. A column of values of one width is cut into chunks of that many rows, so
/// its chunks start on grid points and the index names exactly the chunks that hold a run's
/// elements, however many lists lie between the run and the column. Lighter columns are cut
/// into more rows, a multiple of the cell.
struct IndexEntries {
    /// The bytes of the heaviest column in a grid cell. No grid is laid when zero.
    spacing: u64,
    list_rows: Vec<u64>,
    element_rows: Vec<u64>,
    /// The offset of list zero.
    first: u64,
    /// The last offset written: where the last list ends.
    last: u64,
}

impl IndexEntries {
    fn new(spacing: u64) -> Self {
        Self {
            spacing,
            list_rows: Vec::new(),
            element_rows: Vec::new(),
            first: 0,
            last: 0,
        }
    }

    /// The rows of a grid cell for a column whose rows are `row_bytes` each.
    fn cell(&self, row_bytes: f64) -> u64 {
        if self.spacing == 0 || row_bytes <= 0.0 {
            return 0;
        }
        let rows = (self.spacing as f64 / row_bytes).max(1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "saturating cast of a logarithm that is not negative"
        )]
        let exponent = (rows.log2().round() as u32).min(62);
        1 << exponent
    }

    /// Records the entries among the lists from `first_list` on, which start at `offsets`.
    /// `before` is the offset of the list before them. `position` gives the row of the grid's
    /// column an offset stands at, and a cell of the grid is `cell` of those rows.
    fn extend(
        &mut self,
        first_list: u64,
        before: u64,
        offsets: &[u64],
        cell: u64,
        position: impl Fn(u64) -> u64,
    ) {
        let Some(&last) = offsets.last() else {
            return;
        };
        if first_list == 0 {
            self.first = offsets[0];
        }
        self.last = last;
        if cell == 0 {
            return;
        }
        let last = position(last);
        let mut from = 0;
        // The first grid point past the list before.
        let mut point = (position(before) / cell + 1).saturating_mul(cell);
        while point <= last {
            // The first list to start at or after the point.
            let at = from + offsets[from..].partition_point(|&offset| position(offset) < point);
            let (list, offset) = (first_list + at as u64, offsets[at]);
            let start = position(offset);
            if start > point && list > 0 {
                let previous = if at == 0 { before } else { offsets[at - 1] };
                self.push(list - 1, previous);
            }
            self.push(list, offset);
            from = at;
            point = (start / cell + 1).saturating_mul(cell);
        }
    }

    fn push(&mut self, list: u64, element: u64) {
        if self.list_rows.last() != Some(&list) {
            self.list_rows.push(list);
            self.element_rows.push(element);
        }
    }

    /// The index of `list_count` lists: the entries on the grid between an entry for the first
    /// offset and one for the last.
    fn finish(self, list_count: u64) -> VortexResult<ListElementIndex> {
        let mut list_rows = vec![0];
        let mut element_rows = vec![self.first];
        for (list, element) in self.list_rows.into_iter().zip(self.element_rows) {
            if 0 < list && list < list_count {
                list_rows.push(list);
                element_rows.push(element);
            }
        }
        if list_count > 0 {
            list_rows.push(list_count);
            element_rows.push(self.last);
        }
        ListElementIndex::try_new(list_rows, element_rows)
    }
}

/// Transpose a list column into its `elements`, `offsets`, and (when present) `validity` child
/// sub-streams, rebasing each chunk's local `offsets` to global `u64` positions so the single
/// `offsets` child indexes into the concatenated `elements` child.
///
/// The elements are written as they are stored, including the elements of null lists. A reader
/// never sees those elements, so the elements' definedness marks them as not present (see
/// [`Definedness::list_elements`]) and aggregates skip them. Here the null list in row 1 owns the
/// element `999`:
///
/// ```text
/// list validity:     [valid,    null,   valid]
/// stored lists:      [[10, 11], [999],  [30] ]
/// stored elements:   [10, 11, 999, 30]
/// present elements:  [T,  T,  F,   T ]
/// ```
///
/// The elements' statistics are then min 10, max 30 and null count 0. Aggregating the stored
/// elements would report max 999, and reading `999` as null would report null count 1.
///
/// `first_chunk` establishes nonempty input; `stream` contains the remaining chunks.
/// `validity_tx` is `Some` exactly when the list is nullable. Errors surface to the caller, which
/// joins this against the child writers, rather than being hidden as an early channel close.
async fn transpose_list_column(
    first_chunk: SequentialChunk,
    stream: SendableSequentialStream,
    session: VortexSession,
    elements_tx: Sender<ChildChunk>,
    offsets_tx: Sender<ChildChunk>,
    validity_tx: Option<Sender<ChildChunk>>,
    mut entries: IndexEntries,
) -> VortexResult<ListElementIndex> {
    let mut exec_ctx = session.create_execution_ctx();
    let mut element_base: u64 = 0;
    // The rows of the grid's column written before this chunk.
    let mut column_base: u64 = 0;
    let mut list_rows: u64 = 0;
    let mut first = true;
    let mut chunks = futures::stream::iter([Ok(first_chunk)]).chain(stream);
    while let Some(chunk) = chunks.next().await {
        let (sequence_id, array, defined) = chunk?.into_parts();
        let mut sp = sequence_id.descend();
        let list = canonicalize_to_list(array, &mut exec_ctx)?;
        let elements_definedness = defined.list_elements(&list, &mut exec_ctx)?;
        let ListDataParts {
            elements,
            offsets,
            validity,
            ..
        } = list.into_data_parts();
        let n_elements = elements.len() as u64;
        let row_count = offsets.len().saturating_sub(1);
        let offsets = global_offsets(offsets, element_base, first, &mut exec_ctx)?;
        // Every chunk after the first drops its first offset, which the chunk before it holds.
        let first_list = if first { 0 } else { list_rows + 1 };
        let column = heaviest_column(&elements, &mut exec_ctx)?;
        let cell = match column.rows {
            0 => 0,
            rows => entries.cell(column.bytes as f64 / rows as f64),
        };
        entries.extend(
            first_list,
            element_base,
            offsets.as_slice::<u64>(),
            cell,
            |offset| column_base + column.start(offset - element_base),
        );
        column_base += column.rows;
        let offsets = offsets.into_array();
        element_base += n_elements;
        list_rows += row_count as u64;
        first = false;

        if elements_tx
            .send(SequentialChunk::try_new(
                sp.advance(),
                elements,
                elements_definedness,
            ))
            .await
            .is_err()
            || offsets_tx
                .send(Ok(SequentialChunk::fully_defined(sp.advance(), offsets)))
                .await
                .is_err()
        {
            vortex_bail!("list child writer finished before all chunks were sent");
        }
        if let Some(validity_tx) = &validity_tx {
            let validity = validity
                .execute_mask(row_count, &mut exec_ctx)?
                .into_array();
            // The validity column is absent where the lists are absent.
            let validity_definedness =
                Definedness::try_new(defined.present().clone(), Mask::new_true(defined.len()))?;
            if validity_tx
                .send(SequentialChunk::try_new(
                    sp.advance(),
                    validity,
                    validity_definedness,
                ))
                .await
                .is_err()
            {
                vortex_bail!("list validity writer finished before all chunks were sent");
            }
        }
    }
    entries.finish(list_rows)
}

/// The heaviest column some elements are written as.
struct Heaviest {
    /// Its uncompressed bytes.
    bytes: u64,
    /// Its rows.
    rows: u64,
    /// The rows of the column before each of the elements, and after the last of them. `None`
    /// when the column has a row for each element.
    starts: Option<Vec<u64>>,
}

impl Heaviest {
    /// A column of `bytes` with a row for each of `rows` elements.
    fn own(bytes: u64, rows: u64) -> Self {
        Self {
            bytes,
            rows,
            starts: None,
        }
    }

    /// The rows of the column before the element `element`.
    fn start(&self, element: u64) -> u64 {
        match &self.starts {
            Some(starts) => {
                starts[usize::try_from(element).vortex_expect("an element of a chunk fits usize")]
            }
            None => element,
        }
    }
}

/// The heaviest column `elements` is written as, by uncompressed bytes: the elements
/// themselves, the heaviest column of a field when they are structs, whose fields are written
/// as columns of their own, and the heavier of the offsets and the heaviest column of the
/// elements when they are lists.
///
/// An index entry is for finding chunks, and every column is cut into chunks by its own bytes.
/// So the entries of a list are laid on the rows of the column beneath it that is cut most often:
/// not on a struct, whose bytes no chunk holds together, and not on the lists of a nested
/// list, whose elements are what is cut.
fn heaviest_column(elements: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Heaviest> {
    let rows = elements.len() as u64;
    match elements.dtype() {
        DType::Struct(..) => {
            let fields = elements.clone().execute::<StructArray>(ctx)?;
            let mut heaviest = Heaviest::own(0, rows);
            for field in fields.iter_unmasked_fields() {
                let column = heaviest_column(field, ctx)?;
                if column.bytes > heaviest.bytes {
                    heaviest = column;
                }
            }
            Ok(heaviest)
        }
        DType::List(..) => {
            let ListDataParts {
                elements, offsets, ..
            } = canonicalize_to_list(elements.clone(), ctx)?.into_data_parts();
            let own = Heaviest::own(exact_size(&offsets, ctx)?, rows);
            let column = heaviest_column(&elements, ctx)?;
            if column.bytes <= own.bytes {
                return Ok(own);
            }
            let offsets = offsets
                .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
                .execute::<PrimitiveArray>(ctx)?;
            let starts = offsets
                .as_slice::<u64>()
                .iter()
                .map(|&offset| column.start(offset))
                .collect();
            Ok(Heaviest {
                starts: Some(starts),
                ..column
            })
        }
        _ => Ok(Heaviest::own(exact_size(elements, ctx)?, rows)),
    }
}

/// Canonicalize a list-dtype array into a [`ListArray`].
fn canonicalize_to_list(array: ArrayRef, exec_ctx: &mut ExecutionCtx) -> VortexResult<ListArray> {
    let canonical = array.execute_until::<AnyList>(exec_ctx)?;
    let list = if let Some(list) = canonical.as_opt::<List>() {
        list.into_owned()
    } else if let Some(view) = canonical.as_opt::<ListView>() {
        list_from_list_view(view.into_owned(), exec_ctx)?
    } else {
        unreachable!("AnyList matcher guarantees List or ListView")
    };
    // Sliced lists can retain unused elements, and rebuilding a list view can leave a lazy
    // elements slice. Normalize both before passing their children to serializing strategies.
    list.reset_offsets(false, exec_ctx)
}

/// Rebase a chunk's local `offsets` into global `u64` positions for the whole-column `offsets`
/// child. Each chunk's offsets are shifted by `element_base` (the number of elements already
/// emitted) so they index into the concatenated `elements`. The duplicated boundary offset is
/// dropped on every chunk after the first, so the concatenation of all chunks' contributions is a
/// single monotonic `[0, .., total_elements]` array of length `row_count + 1`.
fn global_offsets(
    offsets: ArrayRef,
    element_base: u64,
    first: bool,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let widened = offsets.cast(DType::Primitive(PType::U64, Nullability::NonNullable))?;
    let based = if element_base == 0 {
        widened
    } else {
        let base = ConstantArray::new(element_base, widened.len()).into_array();
        widened.numeric(base, NumericOperator::Add)?
    };
    let based = if first {
        based
    } else {
        based.slice(1..based.len())?
    };
    // Materialize so the child sub-stream carries a concrete array rather than a lazy expression.
    based.execute::<PrimitiveArray>(exec_ctx)
}

/// Matcher for `Array<List>` or `Array<ListView>`.
struct AnyList;

impl Matcher for AnyList {
    type Match<'a> = ();

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.as_opt::<List>().is_some() || array.as_opt::<ListView>().is_some()).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::LazyLock;

    use futures::stream;
    use hegel::Generator;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_aggregates::null_count::NullCount;
    use vortex_array::ArrayContext;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_session::VortexSession;

    use super::*;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;
    use crate::test::FailingStrategy;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);
    use crate::test::new_session;
    use crate::test::read_zone_stats;

    /// However the lists are sized and cut into chunks, and however many rows of the grid's
    /// column an element holds, every entry names a list and the offset it starts at, the first
    /// and the last entry are for the first and the last offset, and the
    /// elements the index gives for any run of lists hold the run's elements and lie in the
    /// grid cells that hold their rows of the column: but for the cell that starts where the
    /// run ends, which is read when an empty list starts there before the run's end.
    #[vortex_hegel::test(test_cases = 200)]
    fn entries_bound_the_elements_of_any_lists(tc: TestCase) {
        let short = gs::integers::<u64>().max_value(6);
        let long = gs::integers::<u64>().min_value(20).max_value(200);
        let lengths = tc.draw(gs::vecs(gs::one_of(vec![short.boxed(), long.boxed()])).max_size(64));
        let base = tc.draw(gs::integers::<u64>().max_value(40));
        let cell = 1u64 << tc.draw(gs::integers::<u32>().max_value(6));
        let mut offsets = vec![base];
        for length in &lengths {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        let element_rows = offsets[lengths.len()];
        // The rows of the column before each element: one an element, or as many as the
        // lists the elements are hold.
        let nested = tc.draw(gs::booleans());
        let mut starts = vec![0u64];
        for _ in 0..element_rows {
            let rows = if nested {
                tc.draw(gs::integers::<u64>().max_value(9))
            } else {
                1
            };
            starts.push(starts[starts.len() - 1] + rows);
        }
        let position = |offset: u64| starts[usize::try_from(offset).unwrap()];

        // The writer sees the offsets a chunk at a time: the first chunk whole, and every later
        // one without its first offset. A chunk of a lighter column has a grid of larger cells,
        // whose points are points of the smallest cell's grid too.
        let mut entries = IndexEntries::new(1);
        let mut list = 0;
        while list < lengths.len() || list == 0 {
            let chunk = tc.draw(
                gs::integers::<usize>()
                    .min_value(usize::from(list < lengths.len()))
                    .max_value(lengths.len() - list),
            );
            let cell = cell << tc.draw(gs::integers::<u32>().max_value(2));
            if list == 0 {
                entries.extend(0, 0, &offsets[..=chunk], cell, position);
            } else {
                let after = &offsets[list + 1..=list + chunk];
                entries.extend(list as u64 + 1, offsets[list], after, cell, position);
            }
            list += chunk;
            if lengths.is_empty() {
                break;
            }
        }
        let index = entries.finish(lengths.len() as u64).unwrap();
        assert_eq!(index.list_rows().first(), Some(&0));
        assert_eq!(index.list_rows().last(), Some(&(lengths.len() as u64)));
        assert_eq!(index.element_rows().first(), Some(&base));
        assert_eq!(index.element_rows().last(), Some(&element_rows));
        // The largest cell a chunk was given.
        let widest = cell << 2;

        for (&list, &element) in index.list_rows().iter().zip(index.element_rows()) {
            assert_eq!(
                element,
                offsets[usize::try_from(list).unwrap()],
                "{index:?}"
            );
        }
        for start in 0..lengths.len() {
            for end in start + 1..=lengths.len() {
                let range = index.element_range(start as u64..end as u64);
                let (first, last) = (offsets[start], offsets[end]);
                assert!(
                    range.start <= first
                        && position(range.start) >= position(first) / widest * widest,
                    "{start}..{end} @ {cell}: {range:?} {index:?}"
                );
                assert!(
                    last <= range.end
                        && position(range.end) <= (position(last) / widest + 1) * widest,
                    "{start}..{end} @ {cell}: {range:?} {index:?}"
                );
            }
        }
    }

    /// Lists of one length whose elements are of one width: the index names exactly the grid
    /// cells, which are the chunks the elements are cut into, that hold a run's elements.
    #[test]
    fn entries_of_even_lists_name_whole_cells() {
        let (length, cell, lists) = (3u64, 16u64, 100u64);
        let offsets: Vec<u64> = (0..=lists).map(|list| list * length).collect();
        let mut entries = IndexEntries::new(1);
        entries.extend(0, 0, &offsets[..=40], cell, |offset| offset);
        entries.extend(41, offsets[40], &offsets[41..], cell, |offset| offset);
        let index = entries.finish(lists).unwrap();
        for start in 0..lists {
            for end in start + 1..=lists {
                let range = index.element_range(start..end);
                let (first, last) = (start * length, end * length);
                assert!(
                    first / cell * cell <= range.start && range.start <= first,
                    "{start}..{end}: {range:?}"
                );
                assert!(
                    last <= range.end && range.end <= last.div_ceil(cell) * cell,
                    "{start}..{end}: {range:?}"
                );
            }
        }
    }

    fn layout_test_session() -> VortexSession {
        VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_tokio()
    }

    fn flat_list_strategy() -> ListLayoutStrategy {
        ListLayoutStrategy::default()
    }

    async fn write<S: LayoutStrategy>(strategy: &S, array: ArrayRef) -> VortexResult<LayoutRef> {
        let session = layout_test_session();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments,
                stream,
                eof,
                &session,
            )
            .await
    }

    fn i32_list_dtype(nullable: bool) -> DType {
        DType::List(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            if nullable {
                Nullability::Nullable
            } else {
                Nullability::NonNullable
            },
        )
    }

    fn create_basic_list(validity: Validity) -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5].into_array(),
            buffer![0u32, 2, 5, 5].into_array(),
            validity,
            &mut ctx,
        )
        .unwrap()
        .into_array()
    }

    fn zoned_leaf() -> Arc<dyn LayoutStrategy> {
        Arc::new(ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::with_one_default_zone(NonZeroU32::new(3).vortex_expect("non zero")),
        ))
    }

    /// Write `array` through `strategy` on a single-threaded runtime, returning the layout and the
    /// segments it was written to.
    fn write_blocking<S: LayoutStrategy>(
        strategy: S,
        array: ArrayRef,
    ) -> VortexResult<(LayoutRef, Arc<TestSegments>)> {
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        let segments = Arc::new(TestSegments::default());
        let segments2 = Arc::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments2,
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;
        Ok((layout, segments))
    }

    /// The per-zone minimum and maximum of a zoned elements layout.
    fn zone_bounds(
        elements: &LayoutRef,
        segments: &Arc<TestSegments>,
    ) -> VortexResult<(ArrayRef, ArrayRef)> {
        assert!(elements.is::<Zoned>(), "{elements} has no zone map");
        Ok((
            read_zone_stats(elements, segments, &Min.bind(Default::default()))?,
            read_zone_stats(elements, segments, &Max.bind(Default::default()))?,
        ))
    }

    /// The elements of a null list are stored but absent, so the elements' zone map covers only
    /// the elements of valid lists, and does not count the null list's null element.
    #[test]
    fn elements_of_null_lists_are_absent() -> VortexResult<()> {
        let list = ListArray::try_new(
            PrimitiveArray::from_option_iter([Some(1i32), Some(100), None, Some(2), Some(3)])
                .into_array(),
            buffer![0u32, 1, 3, 5].into_array(),
            Validity::from_iter([true, false, true]),
            &mut SESSION.create_execution_ctx(),
        )?
        .into_array();

        let (layout, segments) = write_blocking(
            ListLayoutStrategy::default().with_elements(zoned_leaf()),
            list,
        )?;

        // The elements are stored unchanged, in zones `[1, 100, null]` and `[2, 3]`. In the first
        // zone, only `1` is present.
        let elements = &layout.children()?[0];
        assert_eq!(elements.row_count(), 5);
        let (min, max) = zone_bounds(elements, &segments)?;
        let null_count = read_zone_stats(elements, &segments, &NullCount.bind(EmptyOptions))?;
        let mut ctx = new_session().create_execution_ctx();
        assert_arrays_eq!(
            min,
            PrimitiveArray::from_option_iter([Some(1i32), Some(2)]),
            &mut ctx
        );
        assert_arrays_eq!(
            max,
            PrimitiveArray::from_option_iter([Some(1i32), Some(3)]),
            &mut ctx
        );
        assert_arrays_eq!(
            null_count,
            PrimitiveArray::from_option_iter([Some(0u64), Some(0)]),
            &mut ctx
        );
        Ok(())
    }

    /// A list zoned in its outer-row space under a nullable struct hands the struct's definedness on
    /// to the list writer, whose elements' zone map covers only the elements of the struct's valid
    /// rows.
    #[test]
    fn list_under_nullable_struct_aggregates_elements_of_valid_rows() -> VortexResult<()> {
        let list = ListArray::try_new(
            buffer![1i32, 60, 50, 2].into_array(),
            buffer![0u32, 1, 3, 4].into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )?;
        let array = StructArray::try_from_iter_with_validity(
            [("l", list.into_array())],
            Validity::from_iter([true, false, true]),
        )?
        .into_array();

        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let strategy = TableStrategy::new(Arc::clone(&flat), Arc::clone(&flat))
            .with_list_layout_factory(move |list_layout: ListLayoutStrategy| {
                Arc::new(ZonedStrategy::new(
                    list_layout.with_elements(zoned_leaf()),
                    Arc::clone(&flat),
                    ZonedLayoutOptions::with_one_default_zone(
                        NonZeroU32::new(3).vortex_expect("non zero"),
                    ),
                )) as Arc<dyn LayoutStrategy>
            });
        let (layout, segments) = write_blocking(strategy, array)?;

        // Skip the struct's validity child, then the list's zone map to reach the list layout.
        let list_layout = Arc::clone(&layout.children()?[1]);
        let list_layout = if list_layout.is::<Zoned>() {
            Arc::clone(&list_layout.children()?[0])
        } else {
            list_layout
        };
        // The list in the struct's null row keeps its 60 and 50, but they are absent. The elements
        // are in zones `[1, 60, 50]` and `[2]`.
        assert_eq!(list_layout.children()?[0].row_count(), 4);
        let (min, max) = zone_bounds(&list_layout.children()?[0], &segments)?;
        let mut ctx = new_session().create_execution_ctx();
        assert_arrays_eq!(
            min,
            PrimitiveArray::from_option_iter([Some(1i32), Some(2)]),
            &mut ctx
        );
        assert_arrays_eq!(
            max,
            PrimitiveArray::from_option_iter([Some(1i32), Some(2)]),
            &mut ctx
        );
        Ok(())
    }

    #[tokio::test]
    async fn basic_non_nullable_input() -> VortexResult<()> {
        let list = create_basic_list(Validity::NonNullable);

        let layout = write(&flat_list_strategy(), list).await?;
        assert_eq!(layout.row_count(), 3);

        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.list, dtype: list(i32), children: 2
        ├── elements: vortex.flat, dtype: i32, segment: 0
        └── offsets: vortex.flat, dtype: u64, segment: 1
        ");
        Ok(())
    }

    #[tokio::test]
    async fn basic_nullable_input() -> VortexResult<()> {
        let list = create_basic_list(Validity::Array(
            BoolArray::from_iter([true, false, true]).into_array(),
        ));

        let layout = write(&flat_list_strategy(), list).await?;
        assert_eq!(layout.row_count(), 3);

        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.list, dtype: list(i32)?, children: 3
        ├── elements: vortex.flat, dtype: i32, segment: 0
        ├── offsets: vortex.flat, dtype: u64, segment: 1
        └── validity: vortex.flat, dtype: bool, segment: 2
        ");
        Ok(())
    }

    /// Non-list input dispatches to the fallback strategy unchanged.
    #[tokio::test]
    async fn non_list_input_routes_to_fallback() -> VortexResult<()> {
        let primitive = buffer![1i32, 2, 3].into_array();
        let layout = write(&flat_list_strategy(), primitive).await?;
        insta::assert_snapshot!(layout.display_tree(), @"vortex.flat, dtype: i32, segment: 0");
        Ok(())
    }

    #[rstest]
    #[case::non_nullable(false)]
    #[case::nullable(true)]
    #[tokio::test]
    async fn empty_stream_preserves_dtype_and_row_count(
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        let segments = Arc::new(TestSegments::default());
        let (_, eof) = SequenceId::root().split();
        let empty = stream::empty::<VortexResult<SequentialChunk>>().boxed();
        let stream = SequentialStreamAdapter::new(i32_list_dtype(nullable), empty).sendable();
        let session = layout_test_session();

        let layout = flat_list_strategy()
            .write_stream(
                ArrayContext::empty().into(),
                segments,
                stream,
                eof,
                &session,
            )
            .await?;
        assert_eq!(layout.dtype(), &i32_list_dtype(nullable));
        assert_eq!(layout.row_count(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn list_of_struct_tree() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let struct_array = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2, 3, 4, 5].into_array()),
                ("b", buffer![10i32, 20, 30, 40, 50].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();
        let list = ListArray::try_new(
            struct_array,
            buffer![0u32, 2, 5, 5].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let table_strategy: Arc<dyn LayoutStrategy> =
            Arc::new(TableStrategy::new(Arc::clone(&flat), Arc::clone(&flat)));
        let writer = ListLayoutStrategy::default().with_elements(table_strategy);

        let layout = write(&writer, list).await?;
        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.list, dtype: list({a=i32, b=i32}), children: 2
        ├── elements: vortex.struct, dtype: {a=i32, b=i32}, children: 2
        │   ├── a: vortex.flat, dtype: i32, segment: 1
        │   └── b: vortex.flat, dtype: i32, segment: 2
        └── offsets: vortex.flat, dtype: u64, segment: 0
        ");
        Ok(())
    }

    #[tokio::test]
    async fn list_of_list_tree() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner_list = ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5, 6].into_array(),
            buffer![0u32, 2, 5, 5, 6].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let list = ListArray::try_new(
            inner_list,
            buffer![0u32, 2, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let writer =
            ListLayoutStrategy::default().with_elements(Arc::new(ListLayoutStrategy::default()));
        let layout = write(&writer, list).await?;
        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.list, dtype: list(list(i32)), children: 2
        ├── elements: vortex.list, dtype: list(i32), children: 2
        │   ├── elements: vortex.flat, dtype: i32, segment: 1
        │   └── offsets: vortex.flat, dtype: u64, segment: 2
        └── offsets: vortex.flat, dtype: u64, segment: 0
        ");
        Ok(())
    }

    #[tokio::test]
    async fn list_of_list_of_list_tree() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let innermost = ListArray::try_new(
            buffer![1i32, 2, 3, 4].into_array(),
            buffer![0u32, 2, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let middle = ListArray::try_new(
            innermost,
            buffer![0u32, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let outer = ListArray::try_new(
            middle,
            buffer![0u32, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let writer = ListLayoutStrategy::default().with_elements(Arc::new(
            ListLayoutStrategy::default().with_elements(Arc::new(ListLayoutStrategy::default())),
        ));
        let layout = write(&writer, outer).await?;
        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.list, dtype: list(list(list(i32))), children: 2
        ├── elements: vortex.list, dtype: list(list(i32)), children: 2
        │   ├── elements: vortex.list, dtype: list(i32), children: 2
        │   │   ├── elements: vortex.flat, dtype: i32, segment: 2
        │   │   └── offsets: vortex.flat, dtype: u64, segment: 3
        │   └── offsets: vortex.flat, dtype: u64, segment: 1
        └── offsets: vortex.flat, dtype: u64, segment: 0
        ");
        Ok(())
    }

    #[tokio::test]
    async fn chunked_list_input_with_chunked_strategy_succeeds() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunk0 = ListArray::try_new(
            buffer![1i32, 2, 3].into_array(),
            buffer![0u32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .unwrap()
        .into_array();
        let chunk1 = ListArray::try_new(
            buffer![4i32, 5, 6, 7].into_array(),
            buffer![0u32, 1, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .unwrap()
        .into_array();

        let chunked =
            ChunkedArray::try_new(vec![chunk0, chunk1], i32_list_dtype(false))?.into_array();

        let layout = write(&ChunkedLayoutStrategy::new(flat_list_strategy()), chunked).await?;

        insta::assert_snapshot!(layout.display_tree(), @"
        vortex.chunked, dtype: list(i32), children: 2
        ├── [0]: vortex.list, dtype: list(i32), children: 2
        │   ├── elements: vortex.flat, dtype: i32, segment: 0
        │   └── offsets: vortex.flat, dtype: u64, segment: 1
        └── [1]: vortex.list, dtype: list(i32), children: 2
            ├── elements: vortex.flat, dtype: i32, segment: 2
            └── offsets: vortex.flat, dtype: u64, segment: 3
        ");
        Ok(())
    }

    /// A child writer's own error is reported, not the transpose's failure to send it more chunks.
    #[tokio::test]
    async fn reports_child_writer_error() -> VortexResult<()> {
        let strategy = flat_list_strategy().with_elements(Arc::new(FailingStrategy));
        let chunks = (0..4)
            .map(|_| create_basic_list(Validity::NonNullable))
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let array = ChunkedArray::try_new(chunks, dtype)?.into_array();
        let err = write(&strategy, array).await.unwrap_err();
        assert!(err.to_string().contains(FailingStrategy::MESSAGE), "{err}");
        Ok(())
    }
}
