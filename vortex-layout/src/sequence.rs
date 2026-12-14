// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Weak;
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
    position: Arc<Mutex<Position>>,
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
        SequencePointer(SequenceId {
            id: vec![0],
            position: Default::default(),
        })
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
        // Replacing the parent with its first child cannot cross another live ID.
        self.id.push(0);
        SequencePointer(self)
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
    /// Hold this ID until the ordered operation finishes to keep later callers waiting.
    pub async fn collapse(&mut self) {
        WaitSequenceFuture(self).await;
    }
}

impl Drop for SequenceId {
    fn drop(&mut self) {
        // Take locks in sequence order. If a predecessor finishes before its lock is acquired,
        // retry with the new predecessor. A waiter can proceed only when it becomes the head.
        loop {
            let mut current = self.position.lock();
            let Some(previous) = current.previous.as_ref().and_then(Weak::upgrade) else {
                let wake = current.next.take().and_then(|next| {
                    let mut next = next.lock();
                    next.previous = None;
                    next.waiter.take()
                });
                drop(current);
                if let Some(waker) = wake {
                    waker.wake();
                }
                return;
            };
            drop(current);

            let mut links = previous.lock();
            if links
                .next
                .as_ref()
                .is_none_or(|next| !Arc::ptr_eq(next, &self.position))
            {
                continue;
            }
            let mut current = self.position.lock();
            if let Some(next) = &current.next {
                next.lock().previous = current.previous.clone();
            }
            links.next = current.next.take();
            return;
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
        *next_id.last_mut().vortex_expect("non-empty sequence ID") += 1;
        let position = {
            let mut current = self.0.position.lock();
            let position = Arc::new(Mutex::new(Position {
                previous: Some(Arc::downgrade(&self.0.position)),
                next: current.next.clone(),
                waiter: None,
            }));
            if let Some(next) = current.next.replace(Arc::clone(&position)) {
                next.lock().previous = Some(Arc::downgrade(&position));
            }
            position
        };
        let next_sibling = SequenceId {
            id: next_id,
            position,
        };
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

// Advancing inserts a successor immediately after this position. Descending preserves the
// position. Independent branches can therefore update their disjoint neighbours concurrently.
#[derive(Default)]
struct Position {
    previous: Option<Weak<Mutex<Position>>>,
    next: Option<Arc<Mutex<Position>>>,
    waiter: Option<Waker>,
}

struct WaitSequenceFuture<'a>(&'a mut SequenceId);

impl Future for WaitSequenceFuture<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut position = self.0.position.lock();
        if position.previous.is_none() {
            return Poll::Ready(());
        }
        position.waiter = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// If the future itself is dropped, we don't want to orphan the waker
impl Drop for WaitSequenceFuture<'_> {
    fn drop(&mut self) {
        self.0.position.lock().waiter = None;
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
    use std::sync::Arc;
    use std::time::Duration;

    use futures::FutureExt;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_error::VortexResult;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn collapse_orders_concurrent_descendants_after_cancelled_waits() {
        let mut root = SequenceId::root();
        let granted = Arc::new(Mutex::new(Vec::new()));
        let mut tasks = Vec::new();
        // Keep the first position live until the branches have been assigned.
        let first = root.advance();
        for branch in 0..64 {
            let mut pointer = root.advance().descend();
            let granted = Arc::clone(&granted);
            tasks.push(tokio::spawn(async move {
                let mut left = pointer.advance();
                let unused = pointer.advance();
                let mut right = pointer.downgrade();
                // Cancelling this wait must leave the position usable with a different waker.
                assert!(right.collapse().now_or_never().is_none());
                drop(unused);
                left.collapse().await;
                granted.lock().push((branch, 0));
                drop(left);
                right.collapse().await;
                granted.lock().push((branch, 1));
            }));
        }
        drop(first);
        let mut end = root.downgrade();
        tokio::time::timeout(Duration::from_secs(30), end.collapse())
            .await
            .expect("all descendants must release the final position");
        for task in tasks {
            task.await.expect("branch task must complete");
        }
        let expected: Vec<_> = (0..64).flat_map(|i| [(i, 0), (i, 1)]).collect();
        assert_eq!(*granted.lock(), expected);
    }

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
