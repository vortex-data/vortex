// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reapply a shredding policy to Parquet Variant input during compaction.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Masked;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::Slice;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::filter::FilterArraySlotsExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::slice::SliceArraySlotsExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;

use crate::ParquetVariant;
use crate::arrow::ParquetVariantExportable;

/// Applies a write policy to already shredded Parquet Variants as well as raw input.
///
/// For example, use `with_variant_shredding(Reshred(InferredShredding::default()))`
/// to infer from the new row order during compaction. The wrapped policy controls the
/// sampling interval and target schema. A decision of `None` requests plain storage.
#[derive(Clone, Debug)]
pub struct Reshred<P>(pub P);

impl<P: VariantShreddingPolicy> VariantShreddingPolicy for Reshred<P> {
    fn can_reshred(&self, variant: &VariantArray, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        Ok(VariantShred::can_shred(variant.as_array(), ctx.session())
            && parquet_core(variant.core_storage(), ctx)?)
    }

    fn sample_rows(&self, run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        self.0.sample_rows(run_rows, last_chunk)
    }

    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self.0.schema(sample, ctx)
    }
}

/// Canonical Variant is shared by all storage encodings. Only claim cores that the
/// Parquet conversion handles, including null padding in mixed chunks.
pub(crate) fn parquet_core(core: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    if core.is::<ParquetVariant>() || core.is_empty() {
        return Ok(true);
    }
    if let Some(scalar) = core.as_constant() {
        return Ok(scalar.is_null() || scalar.as_variant().is_variant_null() == Some(true));
    }
    if let Some(slice) = core.as_opt::<Slice>() {
        return parquet_core(slice.child(), ctx);
    }
    if let Some(filter) = core.as_opt::<Filter>() {
        return parquet_core(filter.child(), ctx);
    }
    if let Some(dict) = core.as_opt::<Dict>() {
        return parquet_core(dict.values(), ctx);
    }
    if let Some(masked) = core.as_opt::<Masked>() {
        return parquet_core(masked.child(), ctx);
    }
    if let Some(chunked) = core.as_opt::<Chunked>() {
        for chunk in chunked.iter_chunks() {
            if !parquet_core(chunk, ctx)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if let Some(variant) = core.as_opt::<Variant>() {
        return parquet_core(variant.core_storage(), ctx);
    }
    // A file scan can leave a lazy projection under VariantPack. Never execute
    // an unknown storage encoding here, as it may canonicalize to a Variant over itself.
    if core.is::<ScalarFn>() {
        let resolved = core.clone().execute_until::<ParquetVariantExportable>(ctx)?;
        return parquet_core(&resolved, ctx);
    }
    Ok(false)
}
