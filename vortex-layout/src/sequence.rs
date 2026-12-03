// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;

use futures::Stream;
use futures::StreamExt;
use parking_lot::Mutex;
use pin_project_lite::pin_project;
use vortex_array::ArrayRef;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::dtype::DType;
use vortex_array::stream::ArrayStream;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_utils::aliases::hash_map::HashMap;

/// A hierarchical sequence identifier that exists within a shared universe.
///
/// SequenceIds form a collision-free universe where each ID is represented as a vector
/// of indices (e.g., `[0, 1, 2]`). The API design prevents collisions by only allowing
/// new IDs to be created through controlled advancement or descent operations.
///
/// # Hierarchy and Ordering
///
/// IDs are hierarchical and lexicographically ordered:
/// - `[0]` < `[0, 0]` < `[0, 1]` < `[1]` < `[1, 0]`
/// - A parent ID like `[0, 1]` can spawn children `[0, 1, 0]`, `[0, 1, 1]`, etc.
/// - Sibling IDs are created by advancing: `[0, 0]` → `[0, 1]` → `[0, 2]`
///
/// # Drop Ordering
///
/// When a SequenceId is dropped, it may wake futures waiting for ordering guarantees.
/// The `collapse()` method leverages this to provide deterministic ordering of
/// recursively created sequence IDs.
pub struct SequenceId {
    id: Vec<usize>,
    universe: Arc<Mutex<SequenceUniverse>>,
}

impl PartialEq for SequenceId {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for SequenceId {}

impl PartialOrd for SequenceId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SequenceId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.id.cmp(&other.id)
    }
}

impl Hash for SequenceId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl fmt::Debug for SequenceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SequenceId").field("id", &self.id).finish()
    }
}

impl SequenceId {
    /// Creates a new root sequence universe starting with ID `[0]`.
    ///
    /// Each call to `root()` creates an independent universe with no ordering
    /// guarantees between separate root instances. Within a single universe,
    /// all IDs are strictly ordered.
    pub fn root() -> SequencePointer {
        SequencePointer(SequenceId::new(vec![0], Default::default()))
    }

    /// Creates a child sequence by descending one level in the hierarchy.
    ///
    /// If this SequenceId has ID `[1, 2]`, this method creates the first child
    /// `[1, 2, 0]` and returns a `SequencePointer` that can generate siblings
    /// `[1, 2, 1]`, `[1, 2, 2]`, etc.
    ///
    /// # Ownership
    ///
    /// This method consumes `self`, as the parent ID is no longer needed once
    /// we've descended to work with its children.
    pub fn descend(mut self) -> SequencePointer {
        // Take the parent's id, so that dropping `self` does not touch the universe. The child
        // replaces the parent under one lock acquisition, as every writer task contends on it.
        let parent = mem::take(&mut self.id);
        let mut id = parent.clone();
        id.push(0);
        let key = id.clone();

        let (removed, waker) = {
            let mut universe = self.universe.lock();
            universe.active.insert(key);
            universe.remove(&parent)
        };

        drop(removed);
        if let Some(w) = waker {
            w.wake();
        }

        SequencePointer(SequenceId {
            id,
            universe: Arc::clone(&self.universe),
        })
    }

    /// Waits until all SequenceIds with IDs lexicographically smaller than this one are dropped.
    ///
    /// This async method provides ordering guarantees by ensuring all "prior" sequences
    /// in the universe have been dropped before returning. Combined with the collision-free
    /// API, this guarantees that for this universe no sequences lexicographically smaller than
    /// this one will ever be created again.
    ///
    /// # Ordering Guarantee
    ///
    /// Once `collapse()` returns, you can be certain that:
    /// - All sequences with smaller IDs have been dropped
    /// - No new sequences with smaller IDs can ever be created (due to collision prevention)
    ///
    /// # Use Cases
    ///
    /// This is particularly useful for ordering recursively created work:
    /// - Recursive algorithms that spawn child tasks
    /// - Ensuring deterministic processing order across concurrent operations  
    /// - Converting hierarchical sequence identifiers to linear segment identifiers
    ///
    /// # Returns
    ///
    /// The [`SequenceId`] once all other segment IDs before it have been dropped. The caller can hold
    /// onto the sequence ID essentially as a lock on future calls to [`SequenceId::collapse`]
    /// in order to perform ordered operations.
    pub async fn collapse(&mut self) {
        WaitSequenceFuture(self).await;
    }

    /// This is intentionally not pub. [SequencePointer::advance] is the only allowed way to create
    /// [SequenceId] instances
    fn new(id: Vec<usize>, universe: Arc<Mutex<SequenceUniverse>>) -> Self {
        // NOTE: Apart from `descend`, this is the only place we construct a SequenceId, and
        // we immediately add it to the universe. Clone the key before taking the lock, as every
        // writer task contends on it.
        let key = id.clone();
        universe.lock().active.insert(key);
        Self { id, universe }
    }
}

impl Drop for SequenceId {
    fn drop(&mut self) {
        // An empty id was taken by `descend`, which already removed it from the universe.
        if self.id.is_empty() {
            return;
        }

        let (removed, waker) = self.universe.lock().remove(&self.id);

        // Free the removed key outside the lock.
        drop(removed);
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// A pointer that can advance through sibling sequence IDs.
///
/// SequencePointer is the only mechanism for creating new SequenceIds within
/// a universe.
#[derive(Debug)]
pub struct SequencePointer(SequenceId);

impl SequencePointer {
    /// Splits this pointer into two, where the second is strictly greater than the first.
    pub fn split(mut self) -> (SequencePointer, SequencePointer) {
        (self.split_off(), self)
    }

    /// Split off a pointer to appear before the current one.
    ///
    /// The current pointer is advanced to the next sibling, and we return a new pointer.
    pub fn split_off(&mut self) -> SequencePointer {
        // Advance ourselves to the next sibling, and return a new pointer to the previous one.
        self.advance().descend()
    }

    /// Advances to the next sibling sequence and returns the current one.
    ///
    /// # Ownership
    ///
    /// This method requires `&mut self` because it advances the internal state
    /// to point to the next sibling position.
    pub fn advance(&mut self) -> SequenceId {
        let mut next_id = self.0.id.clone();

        // increment x.y.z -> x.y.(z + 1)
        let last = next_id.last_mut();
        let last = last.vortex_expect("must have at least one element");
        *last += 1;
        let next_sibling = SequenceId::new(next_id, Arc::clone(&self.0.universe));
        mem::replace(&mut self.0, next_sibling)
    }

    /// Converts this pointer into its current SequenceId, consuming the pointer.
    ///
    /// This method is useful when you want to access the current SequenceId
    /// without advancing to the next sibling. Once downgraded, you cannot
    /// create additional siblings from this pointer.
    pub fn downgrade(self) -> SequenceId {
        self.0
    }
}

#[derive(Default)]
struct SequenceUniverse {
    active: BTreeSet<Vec<usize>>,
    wakers: HashMap<Vec<usize>, Waker>,
}

impl SequenceUniverse {
    /// Removes `id` from the active set, returning the removed key and the waker of the new first
    /// active sequence, if one is waiting.
    fn remove(&mut self, id: &[usize]) -> (Option<Vec<usize>>, Option<Waker>) {
        let removed = self.active.take(id);

        // Most sequences are never collapsed, so usually no waker is registered.
        if self.wakers.is_empty() {
            return (removed, None);
        }

        let Some(first) = self.active.first() else {
            // last sequence finished, we must have no pending futures
            unreachable!("all wakers must have been removed");
        };
        let waker = self.wakers.remove(first);
        (removed, waker)
    }
}

struct WaitSequenceFuture<'a>(&'a mut SequenceId);

impl Future for WaitSequenceFuture<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.0.universe.lock();
        let current_first = guard
            .active
            .first()
            .cloned()
            .vortex_expect("if we have a future, we must have at least one active sequence");
        if self.0.id == current_first {
            guard.wakers.remove(&self.0.id);
            return Poll::Ready(());
        }

        guard.wakers.insert(self.0.id.clone(), cx.waker().clone());
        Poll::Pending
    }
}

/// If the future itself is dropped, we don't want to orphan the waker
impl Drop for WaitSequenceFuture<'_> {
    fn drop(&mut self) {
        self.0.universe.lock().wakers.remove(&self.0.id);
    }
}

/// A chunk of a [`SequentialStream`]: its position, its stored rows, and the
/// [`Definedness`] on those rows.
///
/// Container writers store their children unmasked: a struct field holds a value even in rows
/// where the struct is null, and a list holds elements for its null lists. The definedness tells
/// writers that record statistics which logical column to aggregate (see
/// [`DynAccumulator::accumulate_defined`]). It is never written. It has the length of the chunk,
/// and is all true unless an ancestor nulls out rows.
///
/// [`DynAccumulator::accumulate_defined`]: vortex_array::aggregate_fn::DynAccumulator::accumulate_defined
#[derive(Debug)]
pub struct SequentialChunk {
    sequence_id: SequenceId,
    array: ArrayRef,
    definedness: Definedness,
}

impl SequentialChunk {
    /// A chunk of `array` at `sequence_id`. `definedness` must have one row for each row of
    /// `array`.
    pub fn try_new(
        sequence_id: SequenceId,
        array: ArrayRef,
        definedness: Definedness,
    ) -> VortexResult<Self> {
        vortex_ensure_eq!(
            definedness.len(),
            array.len(),
            "Definedness has {} rows for a chunk of length {}",
            definedness.len(),
            array.len()
        );

        Ok(Self {
            sequence_id,
            array,
            definedness,
        })
    }

    /// A chunk of `array` at `sequence_id`, whose every row is present and defined.
    pub fn fully_defined(sequence_id: SequenceId, array: ArrayRef) -> Self {
        let definedness = Definedness::new_true(array.len());
        Self {
            sequence_id,
            array,
            definedness,
        }
    }

    /// The position of the chunk in the stream.
    pub fn sequence_id(&self) -> &SequenceId {
        &self.sequence_id
    }

    /// The stored rows.
    pub fn array(&self) -> &ArrayRef {
        &self.array
    }

    /// The definedness on the rows.
    pub fn definedness(&self) -> &Definedness {
        &self.definedness
    }

    /// The position, the stored rows and the definedness on the rows.
    pub fn into_parts(self) -> (SequenceId, ArrayRef, Definedness) {
        (self.sequence_id, self.array, self.definedness)
    }
}

pub trait SequentialStream: Stream<Item = VortexResult<SequentialChunk>> {
    fn dtype(&self) -> &DType;
}

pub type SendableSequentialStream = Pin<Box<dyn SequentialStream + Send>>;

impl SequentialStream for SendableSequentialStream {
    fn dtype(&self) -> &DType {
        (**self).dtype()
    }
}

pub trait SequentialStreamExt: SequentialStream {
    // not named boxed to prevent clashing with StreamExt
    fn sendable(self) -> SendableSequentialStream
    where
        Self: Sized + Send + 'static,
    {
        Box::pin(self)
    }
}

impl<S: SequentialStream> SequentialStreamExt for S {}

pin_project! {
    pub struct SequentialStreamAdapter<S> {
        dtype: DType,
        #[pin]
        inner: S,
    }
}

impl<S> SequentialStreamAdapter<S> {
    pub fn new(dtype: DType, inner: S) -> Self {
        Self { dtype, inner }
    }
}

impl<S> SequentialStream for SequentialStreamAdapter<S>
where
    S: Stream<Item = VortexResult<SequentialChunk>>,
{
    fn dtype(&self) -> &DType {
        &self.dtype
    }
}

impl<S> Stream for SequentialStreamAdapter<S>
where
    S: Stream<Item = VortexResult<SequentialChunk>>,
{
    type Item = VortexResult<SequentialChunk>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let array = futures::ready!(this.inner.poll_next(cx));
        if let Some(Ok(chunk)) = array.as_ref() {
            assert_eq!(
                chunk.array().dtype(),
                this.dtype,
                "Sequential stream of {} got chunk of {}.",
                chunk.array().dtype(),
                this.dtype
            );
        }

        Poll::Ready(array)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

pub trait SequentialArrayStreamExt: ArrayStream {
    /// Converts the stream to a [`SendableSequentialStream`].
    fn sequenced(self, mut pointer: SequencePointer) -> SendableSequentialStream
    where
        Self: Sized + Send + 'static,
    {
        Box::pin(SequentialStreamAdapter::new(
            self.dtype().clone(),
            StreamExt::map(self, move |item| {
                item.map(|array| SequentialChunk::fully_defined(pointer.advance(), array))
            }),
        ))
    }
}

impl<S: ArrayStream> SequentialArrayStreamExt for S {}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_error::VortexResult;

    use super::*;

    #[test]
    fn chunk_rejects_definedness_of_another_length() -> VortexResult<()> {
        let array = ConstantArray::new(42i32, 3).into_array();
        let error = SequentialChunk::try_new(
            SequenceId::root().advance(),
            array,
            Definedness::new_true(2),
        )
        .expect_err("definedness too short");
        assert!(
            error
                .to_string()
                .contains("Definedness has 2 rows for a chunk of length 3")
        );
        Ok(())
    }
}
