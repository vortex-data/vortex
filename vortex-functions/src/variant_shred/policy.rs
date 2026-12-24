// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::VariantArray;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;

/// Selects and optionally refreshes the shredding schema for a Variant column at write time.
///
/// The writer calls [`sample_rows`](Self::sample_rows) with `last_chunk = None` (`run_rows == 0`)
/// to schedule the initial decision, and with `last_chunk = Some(&variant)` after processing each
/// eligible chunk under the active schema. Whenever [`sample_rows`](Self::sample_rows) returns
/// `Some(n)`, the writer samples up to `n` visible rows, evenly spaced within each eligible chunk,
/// and calls
/// [`schema`](Self::schema). Return `Some(dtype)` to shred matching values, or `None` to leave
/// values unshredded. Wrap the policy in [`Reshred`] to include already shredded batches.
/// Columns may be written concurrently.
pub trait VariantShreddingPolicy: Send + Sync + 'static {
    /// Returns how many eligible rows to sample for the next [`schema`](Self::schema) call,
    /// or `None` to keep the active schema.
    ///
    /// Called with `last_chunk = None` (`run_rows == 0`) initially, and with
    /// `last_chunk = Some(&variant)` after each eligible chunk has been processed under the
    /// active schema — so `variant.core_storage()` and `variant.shredded()` reflect the actual
    /// post-shred result. Returning `Some(0)` calls [`schema`](Self::schema) with an empty sample
    /// (no lookahead); larger requests may span input chunks up to the writer's buffer limit.
    ///
    /// Defaults to `Some(0)` initially (`last_chunk.is_none()`) and `None` thereafter.
    fn sample_rows(&self, _run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        last_chunk.is_none().then_some(0)
    }

    /// Chooses a schema supported by the storage encoding's [`VariantShred`](super::VariantShred)
    /// kernel. `sample` has the column's Variant dtype and may be chunked. It is empty when
    /// [`sample_rows`](Self::sample_rows) returned `Some(0)`.
    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>>;
}

impl<F> VariantShreddingPolicy for F
where
    F: Fn(&ArrayRef, &mut ExecutionCtx) -> VortexResult<Option<DType>> + Send + Sync + 'static,
{
    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self(sample, ctx)
    }
}

impl<P: VariantShreddingPolicy + ?Sized> VariantShreddingPolicy for Arc<P> {
    fn sample_rows(&self, run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        self.as_ref().sample_rows(run_rows, last_chunk)
    }

    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self.as_ref().schema(sample, ctx)
    }
}

/// Applies the same shredding schema to every batch of the selected column or columns.
#[derive(Clone, Debug)]
pub struct FixedShredding(DType);

impl FixedShredding {
    /// Shreds matching values into the typed columns described by `schema`.
    pub fn new(schema: DType) -> Self {
        Self(schema)
    }
}

impl VariantShreddingPolicy for FixedShredding {
    fn schema(&self, _sample: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        Ok(Some(self.0.clone()))
    }
}

/// Applies a write policy to already shredded Variants as well as raw input.
///
/// The wrapped policy controls sampling and schema selection. A decision of `None`
/// requests plain storage. If the input cannot be reshredded, the write fails.
#[derive(Clone, Debug)]
pub struct Reshred<P>(pub P);

/// A column's schema policy and the batches to which the writer applies it.
#[derive(Clone)]
pub struct VariantShredding {
    /// Chooses the sampling schedule and target schema.
    pub policy: Arc<dyn VariantShreddingPolicy>,
    /// Include already shredded batches when sampling and rewriting.
    pub reshred: bool,
}

impl<P: VariantShreddingPolicy> From<P> for VariantShredding {
    fn from(policy: P) -> Self {
        Self {
            policy: Arc::new(policy),
            reshred: false,
        }
    }
}

impl<P: VariantShreddingPolicy> From<Reshred<P>> for VariantShredding {
    fn from(Reshred(policy): Reshred<P>) -> Self {
        Self {
            policy: Arc::new(policy),
            reshred: true,
        }
    }
}
