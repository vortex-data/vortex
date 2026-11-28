// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ExecutionCtx;
use vortex_array::arrays::VariantArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexResult;

/// Selects the schema for a Variant column at write time.
///
/// The writer calls `schema` once per column stream, on its first nonempty unshredded batch.
/// The root column has an empty path. Return `Some(dtype)` to apply that schema to unshredded
/// batches in this stream, or `None` to keep them unshredded. Pre-shredded batches keep their
/// own schemas. Columns may be written concurrently.
pub trait VariantShreddingPolicy: Send + Sync + 'static {
    /// Chooses a schema supported by the storage encoding's [`VariantShred`](super::VariantShred) kernel.
    fn schema(
        &self,
        column: &FieldPath,
        first: &VariantArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>>;
}

impl<F> VariantShreddingPolicy for F
where
    F: Fn(&FieldPath, &VariantArray, &mut ExecutionCtx) -> VortexResult<Option<DType>>
        + Send
        + Sync
        + 'static,
{
    fn schema(
        &self,
        column: &FieldPath,
        first: &VariantArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self(column, first, ctx)
    }
}

impl VariantShreddingPolicy for Arc<dyn VariantShreddingPolicy> {
    fn schema(
        &self,
        column: &FieldPath,
        first: &VariantArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self.as_ref().schema(column, first, ctx)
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
        _first: &VariantArray,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        Ok(Some(self.0.clone()))
    }
}
