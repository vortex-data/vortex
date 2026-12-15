// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Assembling lists from their offsets, validity and elements.

use std::collections::VecDeque;
use std::ops::Range;

use rustc_hash::FxHashMap;
use rustc_hash::FxHashSet;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;
use crate::execution::operators::join;
use crate::execution::operators::join_inlet;
use crate::execution::pipeline::ReadId;
use crate::execution::pipeline::Scan;
use crate::execution::pipeline::Split;
use crate::execution::pipeline::Turn;
use crate::execution::pipeline::ValueCache;
use crate::plan::PlanRef;
use crate::plan::selection::selected;
use crate::source::SegmentId;

/// The inlet holding the offsets of the lists the mask covers, and one more.
pub(crate) const OFFSETS_INLET: usize = 0;
/// The inlet holding the validity of the selected lists, when the list is nullable.
pub(crate) const VALIDITY_INLET: usize = 1;

/// The dtype list offsets are decoded to.
fn wide_offsets_dtype() -> DType {
    DType::Primitive(PType::U64, Nullability::NonNullable)
}

/// The element rows the lists `mask` selects hold, merged where they touch, in order.
///
/// `stored` holds the offsets of the lists `mask` covers, and one more.
fn element_spans(stored: &[u64], mask: &Mask) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut add = |start: usize, end: usize| {
        let (first, last) = (stored[start], stored[end]);
        if first < last {
            match spans.last_mut() {
                Some(span) if span.1 == first => span.1 = last,
                _ => spans.push((first, last)),
            }
        }
    };
    match mask.slices() {
        AllOr::All => add(0, mask.len()),
        AllOr::None => {}
        AllOr::Some(slices) => {
            for &(start, end) in slices {
                add(start, end);
            }
        }
    }
    spans
}

/// The element rows spanning `spans`, and which of them the spans hold. `None` when the spans
/// hold no element.
fn element_selection(spans: &[(u64, u64)]) -> VortexResult<Option<(Range<u64>, Mask)>> {
    let (Some(&(start, _)), Some(&(_, end))) = (spans.first(), spans.last()) else {
        return Ok(None);
    };
    let len = usize::try_from(end - start)?;
    let mask = if spans.len() == 1 {
        Mask::new_true(len)
    } else {
        Mask::from_slices(
            len,
            spans
                .iter()
                .map(|&(first, last)| {
                    Ok((
                        usize::try_from(first - start)?,
                        usize::try_from(last - start)?,
                    ))
                })
                .collect::<VortexResult<Vec<_>>>()?,
        )
    };
    Ok(Some((start..end, mask)))
}

/// Where each selected list starts among the selected elements, and the end of the last.
fn selected_offsets(stored: &[u64], mask: &Mask) -> BufferMut<u64> {
    let mut offsets = BufferMut::<u64>::with_capacity(mask.true_count() + 1);
    match mask.slices() {
        AllOr::All => {
            let base = stored[0];
            offsets.extend(stored.iter().map(|offset| offset - base));
        }
        AllOr::None => offsets.push(0),
        AllOr::Some(slices) => {
            let mut total = 0u64;
            offsets.push(0);
            for &(start, end) in slices {
                for window in stored[start..=end].windows(2) {
                    total += window[1] - window[0];
                    offsets.push(total);
                }
            }
        }
    }
    offsets
}

/// Element segments read before the offsets say which are needed.
#[derive(Default)]
struct Speculation {
    /// Segments asked for and not yet arrived.
    pending: FxHashSet<SegmentId>,
    /// Segments that arrived, kept for the element scan to ask for.
    arrived: FxHashMap<SegmentId, BufferHandle>,
    /// Experiment counters: read-ahead segments the element scan used, and segments it needed
    /// that were not read ahead.
    used: FxHashSet<SegmentId>,
    missed: usize,
}

/// A scan of the elements the selected lists hold, run inside the list's own pipeline.
struct ElementScan {
    scan: Scan,
    /// Reads the scan asked for, by segment, oldest first.
    reads: FxHashMap<SegmentId, VecDeque<ReadId>>,
    /// The elements produced so far, in order.
    elements: Vec<ArrayRef>,
}

enum State {
    /// Waiting for the offsets and validity inlets to close.
    Lists,
    /// Scanning the elements the offsets name.
    Elements(Box<ElementScan>),
    /// Everything has arrived.
    Assemble(Vec<ArrayRef>),
    Done,
}

/// Assembles the lists a mask selects.
///
/// The offsets say which elements the selected lists hold, so the source reads them first, then
/// scans exactly those elements with a scan of its own, whose reads it passes on as its own.
/// The lists are emitted together.
pub(crate) struct ListSource {
    elements: PlanRef,
    offsets_dtype: DType,
    nullable: bool,
    /// The lists to produce, over the rows the offsets cover.
    mask: Mask,
    values: ValueCache,
    row_offset: u64,
    /// The selected lists' offsets among the selected elements, once the stored ones arrived.
    offsets: Option<Buffer<u64>>,
    /// The element segments to ask for before the offsets arrive.
    ahead: Vec<SegmentId>,
    speculation: Speculation,
    state: State,
}

impl ListSource {
    pub(crate) fn new(
        elements: PlanRef,
        offsets_dtype: DType,
        nullable: bool,
        mask: Mask,
        values: ValueCache,
        row_offset: u64,
        ahead: Vec<SegmentId>,
    ) -> Self {
        Self {
            elements,
            offsets_dtype,
            nullable,
            mask,
            values,
            row_offset,
            offsets: None,
            ahead,
            speculation: Speculation::default(),
            state: State::Lists,
        }
    }

    /// Takes the offsets and starts the scan of the elements they name.
    fn start_elements(&mut self, cx: &mut Cx<'_>) -> VortexResult<State> {
        let stored = join_inlet(cx, OFFSETS_INLET, &self.offsets_dtype)?
            .cast(wide_offsets_dtype())?
            .execute::<PrimitiveArray>(cx.exec())?;
        vortex_ensure_eq!(stored.len(), self.mask.len() + 1);
        let stored = stored.as_slice::<u64>();
        vortex_ensure!(stored.is_sorted(), "List offsets decrease");
        self.offsets = Some(selected_offsets(stored, &self.mask).freeze());
        let spans = element_spans(stored, &self.mask);
        let Some((rows, mask)) = element_selection(&spans)? else {
            return Ok(State::Assemble(Vec::new()));
        };
        vortex_ensure!(
            rows.end <= self.elements.row_count(),
            "List offsets name elements {rows:?} of {}",
            self.elements.row_count()
        );
        let len = mask.len();
        let scan = Scan::try_new(
            cx.session().clone(),
            selected(self.elements.clone(), rows.clone(), mask),
            vec![Split {
                rows,
                mask: Mask::new_true(len),
            }],
        )?
        .with_row_offset(self.row_offset)
        .with_value_cache(self.values.clone());
        Ok(State::Elements(Box::new(ElementScan {
            scan,
            reads: FxHashMap::default(),
            elements: Vec::new(),
        })))
    }

    fn assemble(&mut self, elements: Vec<ArrayRef>, cx: &mut Cx<'_>) -> VortexResult<ArrayRef> {
        let elements = join(self.elements.dtype(), elements)?;
        let offsets = self
            .offsets
            .take()
            .ok_or_else(|| vortex_err!("List assembled before its offsets arrived"))?;
        vortex_ensure_eq!(
            offsets.last().copied().unwrap_or(0),
            elements.len() as u64,
            "List elements do not match the selected offsets"
        );
        let offsets = PrimitiveArray::new(offsets, Validity::NonNullable).into_array();
        let offsets = if self.offsets_dtype.as_ptype() == PType::U64 {
            offsets
        } else {
            // The selected elements are no more than the elements the stored offsets span, so
            // they fit the stored type.
            offsets
                .cast(self.offsets_dtype.clone())?
                .execute::<PrimitiveArray>(cx.exec())?
                .into_array()
        };
        let validity = if self.nullable {
            Validity::Array(join_inlet(
                cx,
                VALIDITY_INLET,
                &DType::Bool(Nullability::NonNullable),
            )?)
        } else {
            Validity::NonNullable
        };
        // SAFETY: the offsets start at zero, never decrease, and end at the number of selected
        // elements, which `elements` holds; the validity holds one value per selected list.
        Ok(unsafe { ListArray::new_unchecked(elements, offsets, validity) }.into_array())
    }
}

impl Speculation {
    /// Stores an arrived segment if it was read ahead, or hands it back.
    fn take(&mut self, segment: SegmentId, bytes: BufferHandle) -> Option<BufferHandle> {
        if self.pending.remove(&segment) {
            self.arrived.insert(segment, bytes);
            None
        } else {
            Some(bytes)
        }
    }
}

impl ElementScan {
    /// Runs the scan until it waits for bytes or finishes, passing its reads on through `cx`
    /// unless `speculation` holds them already. Returns whether it has finished.
    fn advance(&mut self, speculation: &mut Speculation, cx: &mut Cx<'_>) -> VortexResult<bool> {
        while let Some((segment, bytes)) = cx.take_segment() {
            let bytes = match speculation.take(segment, bytes) {
                Some(bytes) => bytes,
                None => {
                    // Reads that waited for the read-ahead segment.
                    let bytes = speculation.arrived[&segment].clone();
                    for read in self.reads.remove(&segment).unwrap_or_default() {
                        self.scan.deliver(read, bytes.clone())?;
                    }
                    continue;
                }
            };
            let read = self
                .reads
                .get_mut(&segment)
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| vortex_err!("List elements got segment {segment} unasked"))?;
            self.scan.deliver(read, bytes)?;
        }
        // Reads whose segment was read ahead. Like any driver of a scan, they are delivered
        // only once the scan waits, when it has handed over every read it queued.
        let mut arrived = Vec::new();
        // Reads to pass on. A nested list asks for elements ahead that it may not need, so the
        // scan can finish without them: they are passed on only once the scan waits.
        let mut missed = Vec::new();
        loop {
            match self.scan.step()? {
                Turn::Read(read) => {
                    if let Some(bytes) = speculation.arrived.get(&read.segment_id) {
                        speculation.used.insert(read.segment_id);
                        arrived.push((read.id, bytes.clone()));
                        continue;
                    }
                    self.reads
                        .entry(read.segment_id)
                        .or_default()
                        .push_back(read.id);
                    if speculation.pending.contains(&read.segment_id) {
                        speculation.used.insert(read.segment_id);
                    } else {
                        missed.push(read.segment_id);
                    }
                }
                Turn::Output(_, array) => self.elements.push(array),
                Turn::Waiting if arrived.is_empty() => {
                    speculation.missed += missed.len();
                    for segment in missed {
                        cx.request_read(segment);
                    }
                    return Ok(false);
                }
                Turn::Waiting => {
                    for (read, bytes) in arrived.drain(..) {
                        self.scan.deliver(read, bytes)?;
                    }
                }
                Turn::Done => return Ok(true),
            }
        }
    }
}

impl Source for ListSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        if matches!(self.state, State::Lists) {
            if !self.ahead.is_empty() {
                for segment in std::mem::take(&mut self.ahead) {
                    self.speculation.pending.insert(segment);
                    cx.request_read(segment);
                }
                return Ok(SourceReady::Blocked(SourceBlocked::Io));
            }
            while let Some((segment, bytes)) = cx.take_segment() {
                vortex_ensure!(
                    self.speculation.take(segment, bytes).is_none(),
                    "List got segment {segment} unasked"
                );
            }
            // A multi-inlet sink may close its outlet in a run after its last push, so an inlet
            // is complete only once it closes.
            for index in 0..1 + usize::from(self.nullable) {
                if !cx.inlet(index).closed() {
                    return Ok(SourceReady::Blocked(SourceBlocked::Inlet(index)));
                }
            }
            self.state = self.start_elements(cx)?;
        }
        if let State::Elements(scan) = &mut self.state {
            if !scan.advance(&mut self.speculation, cx)? {
                return Ok(SourceReady::Blocked(SourceBlocked::Io));
            }
            self.state = State::Assemble(std::mem::take(&mut scan.elements));
            if std::env::var_os("VORTEX_LIST_GUESS_STATS").is_some() {
                let ahead = self.speculation.arrived.len() + self.speculation.pending.len();
                eprintln!(
                    "listguess ahead {ahead} used {} missed {}",
                    self.speculation.used.len(),
                    self.speculation.missed
                );
            }
            self.speculation = Speculation::default();
        }
        Ok(SourceReady::Ready)
    }
}

impl Operator for ListSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        match std::mem::replace(&mut self.state, State::Done) {
            State::Assemble(elements) => Ok(Step::Final(self.assemble(elements, cx)?)),
            State::Done => Ok(Step::End),
            State::Lists | State::Elements(_) => {
                Err(vortex_err!("List computed before its elements arrived"))
            }
        }
    }
}
