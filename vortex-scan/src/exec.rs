// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! An opened scan: a flag, a progress reader and a stream factory, which name no engine type.

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;

use futures::Stream;
use futures::StreamExt;
use futures::stream::BoxStream;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;

/// Creates one stream over an opened scan's shared work.
type NewStream = dyn Fn() -> BoxStream<'static, VortexResult<ArrayRef>> + Send + Sync;

/// Reads an opened scan's progress. Never blocks.
type ReadProgress = dyn Fn() -> Progress + Send + Sync;

/// How many units of an opened scan's work its streams have claimed, out of how many are known.
///
/// `total` grows as planners discover work, so the ratio is an estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    /// The units streams have claimed.
    pub claimed: usize,
    /// The units known so far.
    pub total: usize,
}

/// Set at most once, when a stream created afterwards would find no work. Clones share the flag.
#[derive(Clone, Debug, Default)]
pub struct ExhaustedFlag(Arc<AtomicBool>);

impl ExhaustedFlag {
    /// A flag that is not set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the flag. Later calls do nothing.
    pub fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether the flag is set.
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// An opened scan, whose streams share its work.
///
/// A host polls one [`stream`](Self::stream) per thread or partition. Together the streams of
/// one `ScanExec` return every row once, in no order across streams; the number of streams a
/// host polls is its parallelism. Clones share the work.
#[derive(Clone)]
pub struct ScanExec {
    dtype: DType,
    exhausted: ExhaustedFlag,
    new_stream: Arc<NewStream>,
    progress: Option<Arc<ReadProgress>>,
}

impl ScanExec {
    /// An opened scan whose streams come from `new_stream`, which returns one stream over the
    /// shared work and reads nothing. The source sets `exhausted` once a stream created afterwards
    /// would find no work.
    pub fn new(
        dtype: DType,
        exhausted: ExhaustedFlag,
        new_stream: Arc<dyn Fn() -> BoxStream<'static, VortexResult<ArrayRef>> + Send + Sync>,
    ) -> Self {
        Self {
            dtype,
            exhausted,
            new_stream,
            progress: None,
        }
    }

    /// Reports the scan's progress through `progress`, which must never block.
    pub fn with_progress(mut self, progress: Arc<dyn Fn() -> Progress + Send + Sync>) -> Self {
        self.progress = Some(progress);
        self
    }

    /// The dtype of the scan's arrays.
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    /// One stream over the scan's remaining work, for one host thread or partition.
    pub fn stream(&self) -> ScanStream {
        ScanStream((self.new_stream)())
    }

    /// Whether a stream created now would find no work. Monotonic; never blocks.
    pub fn is_exhausted(&self) -> bool {
        self.exhausted.is_set()
    }

    /// The scan's progress, when the source reports it.
    pub fn progress(&self) -> Option<Progress> {
        self.progress.as_ref().map(|progress| progress())
    }

    /// Whether a stream created now could claim work at once: the scan is not exhausted and,
    /// where the source reports progress, some known unit is unclaimed. A scan with nothing to
    /// claim now may still find more as its planners discover work; the streams already polling it
    /// take that work. Never blocks.
    pub fn has_unclaimed(&self) -> bool {
        !self.is_exhausted()
            && self
                .progress()
                .is_none_or(|progress| progress.claimed < progress.total)
    }
}

impl fmt::Debug for ScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanExec")
            .field("dtype", &self.dtype)
            .field("exhausted", &self.exhausted.is_set())
            .finish_non_exhaustive()
    }
}

/// One stream of an opened scan. It computes on the thread that polls it.
pub struct ScanStream(BoxStream<'static, VortexResult<ArrayRef>>);

impl ScanStream {
    /// The stream as a boxed stream.
    pub fn boxed(self) -> BoxStream<'static, VortexResult<ArrayRef>> {
        self.0
    }
}

impl Stream for ScanStream {
    type Item = VortexResult<ArrayRef>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_next_unpin(cx)
    }
}

/// A row limit shared by the streams of one scan. Without a limit it keeps every row.
#[derive(Clone, Debug)]
pub struct RowLimit(Option<Arc<AtomicU64>>);

impl RowLimit {
    /// A budget of `limit` rows, or no limit.
    pub fn new(limit: Option<u64>) -> Self {
        Self(limit.map(|limit| Arc::new(AtomicU64::new(limit))))
    }

    /// The rows of `array` the budget still grants, from its start, taken from the budget.
    /// `None` once the budget is spent.
    pub fn trim(&self, array: ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let Some(remaining) = &self.0 else {
            return Ok(Some(array));
        };
        let requested = array.len() as u64;
        let before = remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                Some(left.saturating_sub(requested))
            })
            .unwrap_or_else(|left| left);
        let granted = before.min(requested);
        if granted == 0 {
            return Ok(None);
        }
        if granted == requested {
            return Ok(Some(array));
        }
        let granted = usize::try_from(granted)?;
        Ok(Some(array.slice(0..granted)?))
    }

    /// Whether the budget is spent.
    pub fn is_exhausted(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|remaining| remaining.load(Ordering::Relaxed) == 0)
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;

    use super::RowLimit;

    #[test]
    fn trim_takes_from_a_shared_budget() -> VortexResult<()> {
        let limit = RowLimit::new(Some(5));
        let other = limit.clone();
        let array = buffer![1i32, 2, 3].into_array();
        assert_eq!(limit.trim(array.clone())?.map(|a| a.len()), Some(3));
        assert_eq!(other.trim(array.clone())?.map(|a| a.len()), Some(2));
        assert!(limit.is_exhausted());
        assert!(limit.trim(array)?.is_none());
        Ok(())
    }

    #[test]
    fn no_limit_keeps_every_row() -> VortexResult<()> {
        let limit = RowLimit::new(None);
        let array = buffer![1i32, 2, 3].into_array();
        assert_eq!(limit.trim(array)?.map(|a| a.len()), Some(3));
        assert!(!limit.is_exhausted());
        Ok(())
    }
}
