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
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListDataParts;
use vortex_array::arrays::listview::list_from_list_view;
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
use crate::plan::physical::ElementIndex;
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
    anchor_bytes: u64,
}

/// The uncompressed bytes of elements between the anchors of the element index a list layout
/// records. It is the size the file writer cuts the chunks of a leaf column at, so an anchor
/// names about one chunk of each leaf whatever an element is: a byte, a string, a struct or a
/// list of any of them. The index costs about five bytes for each of these, next to the layout
/// of the chunk it names.
pub const ANCHOR_BYTES: u64 = 1 << 20;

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
            // Experiment (experiments/list-v2): `VORTEX_LIST_ANCHOR_ELEMENTS` is the spacing in
            // elements instead, and `VORTEX_LIST_ANCHOR_BYTES` overrides the one in bytes.
            anchor_bytes: env_or(
                "VORTEX_LIST_ANCHOR_ELEMENTS",
                env_or("VORTEX_LIST_ANCHOR_BYTES", ANCHOR_BYTES),
            ),
        }
    }
}

/// Experiment (experiments/list-v2): an environment override of a writer default.
fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

impl ListLayoutStrategy {
    /// Anchors the element index about every `anchor_bytes` uncompressed bytes of elements.
    /// No index is written when it is zero.
    pub fn with_element_index(mut self, anchor_bytes: u64) -> Self {
        self.anchor_bytes = anchor_bytes;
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
            Anchors::new(self.anchor_bytes),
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

        Ok(ListLayout::new_indexed(
            dtype,
            elements_layout,
            offsets_layout,
            validity_layout,
            index,
        )
        .into_layout())
    }
}

/// The anchors of an element index, recorded as the offsets are written.
///
/// A list is anchored when the elements since the last anchor weigh a spacing of uncompressed
/// bytes or more. The list before it is anchored too when it alone weighs that much, so that
/// the lists that end before a heavy list are not read with it. The elements the index gives
/// for a run of lists then start less than one spacing before the run's elements and end less
/// than two after them.
///
/// The spacing is in bytes and not in elements because a reader pays for bytes: 65,536 elements
/// are a fraction of a chunk of bits and sixty chunks of kilobyte strings, and the elements of
/// an outer list are lists themselves. An element weighs the average of its chunk.
struct Anchors {
    /// The bytes of elements between anchors. No index is recorded when zero.
    spacing: u64,
    lists: Vec<u64>,
    elements: Vec<u64>,
    /// The bytes of elements from the last anchor to the end of the chunks seen so far.
    since: f64,
    /// The offset of list zero.
    first: u64,
}

impl Anchors {
    fn new(spacing: u64) -> Self {
        Self {
            spacing,
            lists: Vec::new(),
            elements: Vec::new(),
            since: 0.0,
            first: 0,
        }
    }

    /// Records the anchors among the lists from `first_list` on, which start at `offsets` and
    /// whose elements weigh `element_bytes` each. `before` is the offset of the list before
    /// them.
    fn extend(&mut self, first_list: u64, before: u64, offsets: &[u64], element_bytes: f64) {
        if self.spacing == 0 {
            return;
        }
        let Some(&last) = offsets.last() else {
            return;
        };
        if first_list == 0 {
            self.first = offsets[0];
        }
        if element_bytes <= 0.0 {
            return;
        }
        let spacing = self.spacing as f64;
        // Bytes are counted from the element row `origin`, with `carried` of them before it.
        let (mut origin, mut carried) = (before, self.since);
        let mut from = 0;
        loop {
            // The first list to start a spacing or more past the last anchor.
            let rows = ((spacing - carried) / element_bytes).ceil().max(0.0);
            let target = origin.saturating_add(rows as u64);
            let at = from + offsets[from..].partition_point(|&offset| offset < target);
            let Some(&offset) = offsets.get(at) else {
                break;
            };
            let list = first_list + at as u64;
            let previous = if at == 0 { before } else { offsets[at - 1] };
            if list > 0
                && (offset - previous) as f64 * element_bytes >= spacing
                && self.lists.last() != Some(&(list - 1))
            {
                self.lists.push(list - 1);
                self.elements.push(previous);
            }
            self.lists.push(list);
            self.elements.push(offset);
            (origin, carried) = (offset, 0.0);
            from = at + 1;
        }
        self.since = carried + (last - origin) as f64 * element_bytes;
    }

    /// The index of `list_rows` lists holding `element_rows` elements.
    fn finish(self, list_rows: u64, element_rows: u64) -> VortexResult<Option<ElementIndex>> {
        if self.spacing == 0 {
            return Ok(None);
        }
        // List zero is always anchored, so that a list with an index is told from one without.
        let mut lists = vec![0];
        let mut elements = vec![self.first.min(element_rows)];
        for (list, element) in self.lists.into_iter().zip(self.elements) {
            if list > 0 {
                lists.push(list);
                elements.push(element);
            }
        }
        Ok(Some(ElementIndex::try_new(
            lists,
            elements,
            list_rows,
            element_rows,
        )?))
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
    mut anchors: Anchors,
) -> VortexResult<Option<ElementIndex>> {
    let mut exec_ctx = session.create_execution_ctx();
    let by_elements = std::env::var("VORTEX_LIST_ANCHOR_ELEMENTS").is_ok();
    let mut element_base: u64 = 0;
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
        // An element weighs the average of its chunk, and nothing when the chunk is empty.
        let element_bytes = match n_elements {
            0 => 0.0,
            // Experiment (experiments/list-v2): space the anchors by elements.
            _ if by_elements => 1.0,
            n => exact_size(&elements, &mut exec_ctx)? as f64 / n as f64,
        };
        anchors.extend(
            first_list,
            element_base,
            offsets.as_slice::<u64>(),
            element_bytes,
        );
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
    anchors.finish(list_rows, element_base)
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

    /// However the lists are sized and cut into chunks, and whatever the elements of a chunk
    /// weigh, every anchor names a list and the offset it starts at, and the elements the index
    /// gives for any run of lists hold the run's elements and reach less than one spacing of
    /// bytes before them and less than two after.
    #[vortex_hegel::test(test_cases = 200)]
    fn anchors_bound_the_elements_of_any_lists(tc: TestCase) {
        let short = gs::integers::<u64>().max_value(6);
        let long = gs::integers::<u64>().min_value(20).max_value(200);
        let lengths = tc.draw(gs::vecs(gs::one_of(vec![short.boxed(), long.boxed()])).max_size(64));
        let base = tc.draw(gs::integers::<u64>().max_value(40));
        let spacing = tc.draw(gs::integers::<u64>().min_value(1).max_value(64));
        let mut offsets = vec![base];
        for length in &lengths {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        let element_rows = offsets[lengths.len()];

        // The writer sees the offsets a chunk at a time: the first chunk whole, and every later
        // one without its first offset. The elements of each chunk weigh 1, 2 or 4 bytes.
        // `bytes[row]` is the bytes of the elements before element row `row`.
        let mut bytes = vec![0u64; usize::try_from(element_rows).unwrap() + 1];
        let mut anchors = Anchors::new(spacing);
        let mut list = 0;
        while list < lengths.len() || list == 0 {
            let chunk = tc.draw(
                gs::integers::<usize>()
                    .min_value(usize::from(list < lengths.len()))
                    .max_value(lengths.len() - list),
            );
            let weight = 1u64 << tc.draw(gs::integers::<u32>().max_value(2));
            let rows = if list == 0 { 0 } else { offsets[list] }..offsets[list + chunk];
            for row in rows {
                let row = usize::try_from(row).unwrap();
                bytes[row + 1] = bytes[row] + weight;
            }
            if list == 0 {
                anchors.extend(0, 0, &offsets[..=chunk], weight as f64);
            } else {
                let after = &offsets[list + 1..=list + chunk];
                anchors.extend(list as u64 + 1, offsets[list], after, weight as f64);
            }
            list += chunk;
            if lengths.is_empty() {
                break;
            }
        }
        let index = anchors
            .finish(lengths.len() as u64, element_rows)
            .unwrap()
            .unwrap();
        let bytes = |row: u64| bytes[usize::try_from(row).unwrap()];

        for (&list, &element) in index.lists().iter().zip(index.elements()) {
            assert_eq!(element, offsets[usize::try_from(list).unwrap()], "{index:?}");
        }
        for start in 0..lengths.len() {
            for end in start + 1..=lengths.len() {
                let range = index.element_range(start as u64..end as u64);
                let (first, last) = (offsets[start], offsets[end]);
                assert!(
                    range.start <= first
                        && bytes(first) - bytes(range.start) < spacing.max(bytes(base) + 1),
                    "{start}..{end} @ {spacing}: {range:?} {index:?}"
                );
                assert!(
                    last <= range.end && bytes(range.end) - bytes(last) < 2 * spacing,
                    "{start}..{end} @ {spacing}: {range:?} {index:?}"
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
