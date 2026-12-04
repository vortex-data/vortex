// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexResult;

/// Selects the schema for a Variant column at write time.
///
/// The writer makes one decision per column stream that contains nonempty unshredded input.
/// The root column has an empty path. Return `Some(dtype)` to shred matching values, or
/// `None` to leave the column unshredded. Pre-shredded batches keep their own schemas.
/// Columns may be written concurrently. A closure over the column path is a zero-sample policy.
pub trait VariantShreddingPolicy: Send + Sync + 'static {
    /// Requests a prefix of unshredded rows, across input chunks. Zero requires no lookahead.
    /// The sample can be shorter at end of stream or when the writer reaches its buffer limit.
    fn sample_rows(&self, _column: &FieldPath) -> usize {
        0
    }

    /// Chooses a schema supported by the storage encoding's [`VariantShred`](super::VariantShred) kernel.
    /// `sample` has the column's Variant dtype and may be chunked. It is empty for a zero-row request.
    fn schema(
        &self,
        column: &FieldPath,
        sample: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>>;
}

impl<F> VariantShreddingPolicy for F
where
    F: Fn(&FieldPath) -> VortexResult<Option<DType>> + Send + Sync + 'static,
{
    fn schema(
        &self,
        column: &FieldPath,
        _sample: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self(column)
    }
}

impl VariantShreddingPolicy for Arc<dyn VariantShreddingPolicy> {
    fn sample_rows(&self, column: &FieldPath) -> usize {
        self.as_ref().sample_rows(column)
    }

    fn schema(
        &self,
        column: &FieldPath,
        sample: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self.as_ref().schema(column, sample, ctx)
    }
}

/// Applies a single shredding schema to every Variant column.
#[derive(Clone, Debug)]
pub struct FixedShredding(DType);

impl FixedShredding {
    /// Shreds matching values into the typed columns described by `schema`.
    pub fn new(schema: DType) -> Self {
        Self(schema)
    }
}

impl VariantShreddingPolicy for FixedShredding {
    fn schema(
        &self,
        _column: &FieldPath,
        _sample: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        Ok(Some(self.0.clone()))
    }
}
