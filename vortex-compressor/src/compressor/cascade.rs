// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Core cascading compression flow.

use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::is_constant::supports_is_constant;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::UnionArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::union::UnionArrayExt;
use vortex_array::arrays::union::UnionArraySlotsExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::CascadingCompressor;
use super::constant;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;
use crate::trace;

/// A complete compressed output that a scheme produced while estimating its ratio.
///
/// An estimate callback may store one in its [`ArrayAndStats`]. Its size is a measurement, while
/// the winning scheme was picked on an estimate, so the compressor keeps the trial output
/// whenever it is smaller than what the winner actually produced.
#[derive(Debug)]
pub(crate) struct TrialOutput {
    /// The scheme that produced the output.
    pub(crate) scheme: SchemeId,
    /// The compressed array.
    pub(crate) array: ArrayRef,
}

/// Default scheme for `FixedSizeList` that keeps the list dense and compresses its elements and
/// validity. Competes on a sample against whole-list schemes (such as sparse) via `AlwaysUse`,
/// so only the winner runs on the full column.
#[derive(Debug)]
struct FixedSizeListDenseScheme;

impl Scheme for FixedSizeListDenseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.fixed_size_list.dense"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::FixedSizeList(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![FixedSizeList.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let fsl_array = data
            .array()
            .clone()
            .execute::<FixedSizeListArray>(exec_ctx)?;
        compressor.compress_fsl_dense(&fsl_array, &compress_ctx, exec_ctx)
    }
}

/// Default scheme for `Extension` that compresses its underlying storage array. Competes on a
/// sample against extension schemes (such as temporal) via `AlwaysUse`, so only the winner runs on
/// the full column.
#[derive(Debug)]
struct ExtensionStorageScheme;

impl Scheme for ExtensionStorageScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.ext.storage"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Extension(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Extension.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let ext_array = data.array().clone().execute::<ExtensionArray>(exec_ctx)?;
        compressor.compress_extension_storage(&ext_array, &compress_ctx, exec_ctx)
    }
}

/// The outcome of [`CascadingCompressor::choose_and_compress`].
enum Selection {
    /// A scheme, or the compressor's own empty, null or constant handling, produced a new array.
    Compressed(ArrayRef),
    /// Nothing beat the input, which is handed back as it was, with its null count when the
    /// statistics generated while choosing a scheme already hold it.
    Unchanged(ArrayRef, Option<u32>),
}

impl Selection {
    /// Hands back the input of an evaluation that nothing beat, keeping the null count its
    /// statistics found.
    fn unchanged(data: ArrayAndStats) -> Self {
        let null_count = data.cached_null_count();
        Selection::Unchanged(data.into_array(), null_count)
    }
}

impl CascadingCompressor {
    /// Compresses an array using cascading adaptive compression.
    ///
    /// First canonicalizes and compacts the array, then applies optimal compression schemes.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.compress_with_ctx(array, CompressorContext::new(), exec_ctx)
    }

    /// Compresses `array` starting from `compress_ctx`.
    pub(super) fn compress_with_ctx(
        &self,
        array: &ArrayRef,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let before_nbytes = exact_uncompressed_size(array, exec_ctx)?;
        let span = trace::compress_span(array.len(), array.dtype(), before_nbytes);
        let _enter = span.enter();

        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let compressed = self.compress_canonical(compact, compress_ctx, exec_ctx)?;

        trace::record_compress_outcome(&span, before_nbytes, compressed.nbytes());

        Ok(compressed)
    }

    /// Compresses a child array of a cascading scheme.
    ///
    /// The compressor calls this for the children a scheme registers in its
    /// [`Encoded`](crate::scheme::Encoded). A scheme that implements only the deprecated
    /// [`Scheme::compress`] calls it for its own children.
    ///
    /// If the cascade budget is exhausted, the child is returned as-is, apart from the validity of
    /// a canonical leaf, which is still compressed. Otherwise, the child context is created by
    /// descending and recording the parent scheme + child index, and compression proceeds
    /// normally.
    ///
    /// # Errors
    ///
    /// Returns an error if compression fails.
    pub fn compress_child(
        &self,
        child: &ArrayRef,
        parent_ctx: &CompressorContext,
        parent_id: SchemeId,
        child_index: usize,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if parent_ctx.finished_cascading() {
            trace::cascade_exhausted(parent_id, child_index);
            if !child.is_canonical() {
                return Ok(child.clone());
            }
            let canonical = child.clone().execute::<Canonical>(exec_ctx)?;
            return Ok(self
                .compress_leaf_validity(canonical, None, parent_ctx, exec_ctx)?
                .into_array());
        }

        let canonical = child.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;

        let child_ctx = parent_ctx
            .clone()
            .descend_with_scheme(parent_id, child_index);
        self.compress_canonical(compact, child_ctx, exec_ctx)
    }

    /// Compresses a canonical array by dispatching to type-specific logic.
    ///
    /// # Errors
    ///
    /// Returns an error if compression of any sub-array fails.
    pub(super) fn compress_canonical(
        &self,
        array: Canonical,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        match array {
            Canonical::Null(null_array) => Ok(null_array.into_array()),
            leaf @ (Canonical::Bool(_)
            | Canonical::Primitive(_)
            | Canonical::Decimal(_)
            | Canonical::VarBinView(_)) => self.compress_leaf(leaf, compress_ctx, exec_ctx),
            // No scheme handles fixed-size binary yet, so only its validity is compressed.
            leaf @ Canonical::FixedSizeBinary(_) => Ok(self
                .compress_leaf_validity(leaf, None, &compress_ctx, exec_ctx)?
                .into_array()),
            Canonical::Struct(struct_array) => {
                let fields = struct_array
                    .iter_unmasked_fields()
                    .map(|field| self.compress_with_ctx(field, compress_ctx.fresh_root(), exec_ctx))
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(StructArray::try_new(
                    struct_array.names().clone(),
                    fields,
                    struct_array.len(),
                    self.resolve_validity_with_len(
                        struct_array.validity()?,
                        struct_array.len(),
                        &compress_ctx,
                        exec_ctx,
                    )?,
                )?
                .into_array())
            }
            Canonical::Union(union_array) => {
                let type_ids = self.compress_with_ctx(
                    union_array.type_ids(),
                    compress_ctx.fresh_root(),
                    exec_ctx,
                )?;
                let children = union_array
                    .iter_children()
                    .map(|child| self.compress_with_ctx(child, compress_ctx.fresh_root(), exec_ctx))
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(
                    UnionArray::try_new(type_ids, union_array.variants().clone(), children)?
                        .into_array(),
                )
            }
            Canonical::List(list_view_array) => {
                // A single-row `ListView` is always contiguous, so converting it to `List` trims
                // unreferenced elements (`list_from_list_view` widens offsets if needed).
                if list_view_array.is_zero_copy_to_list()
                    || list_view_array.is_empty()
                    || list_view_array.elements().is_empty()
                    || list_view_array.len() == 1
                {
                    let list_array = list_from_list_view(list_view_array, exec_ctx)?;
                    self.compress_list_array(list_array, compress_ctx, exec_ctx)
                } else {
                    self.compress_list_view_array(list_view_array, compress_ctx, exec_ctx)
                }
            }
            Canonical::Map(map_array) => self.compress_map_array(map_array, compress_ctx, exec_ctx),
            Canonical::FixedSizeList(fsl_array) => {
                // Canonicalize the elements first, so that schemes see the list's real size and
                // their output is accepted only if it beats it.
                let elements = fsl_array
                    .elements()
                    .clone()
                    .execute::<CanonicalValidity>(exec_ctx)?
                    .0
                    .compact(exec_ctx)?
                    .into_array();
                let fsl_array = FixedSizeListArray::try_new(
                    elements,
                    fsl_array.list_size(),
                    fsl_array.validity()?,
                    fsl_array.len(),
                )?;

                // Schemes over the whole list (such as sparse) compete on a sample against
                // `FixedSizeListDenseScheme` so only the winner runs on the full column.
                if let Selection::Compressed(compressed) = self.choose_and_compress(
                    Canonical::FixedSizeList(fsl_array.clone()),
                    Some(&FixedSizeListDenseScheme),
                    compress_ctx.clone(),
                    exec_ctx,
                )? {
                    return Ok(compressed);
                }

                self.compress_fsl_dense(&fsl_array, &compress_ctx, exec_ctx)
            }
            Canonical::Extension(ext_array) => {
                // Extension schemes (such as temporal) compete on a sample against
                // `ExtensionStorageScheme` so only the winner runs on the full column.
                if let Selection::Compressed(compressed) = self.choose_and_compress(
                    Canonical::Extension(ext_array.clone()),
                    Some(&ExtensionStorageScheme),
                    compress_ctx.clone(),
                    exec_ctx,
                )? {
                    return Ok(compressed);
                }

                // A canonical extension array's storage is only canonical at its top level,
                // so an unchanged input can still hold lazy, unserializable arrays.
                self.compress_extension_storage(&ext_array, &compress_ctx, exec_ctx)
            }
            Canonical::Variant(variant_array) => {
                // Storage under a lazy array, such as a slice, would be written with it.
                // Executing it yields the storage encoding, which executes to a Variant over
                // itself, and builds chunks of storage into one.
                let executed = variant_array
                    .core_storage()
                    .clone()
                    .execute::<VariantArray>(exec_ctx)?;
                let core_storage = if executed.shredded().is_none() {
                    executed.core_storage().clone()
                } else {
                    variant_array.core_storage().clone()
                };
                let core_storage = self
                    .variant_storage
                    .as_deref()
                    .unwrap_or(self)
                    .compress_physical_slots(&core_storage, exec_ctx)?;
                let shredded = variant_array
                    .shredded()
                    .map(|arr| {
                        // Avoid stack-overflow for variant shredded values
                        if arr.is::<Variant>() {
                            self.compress_physical_slots(arr, exec_ctx)
                        } else {
                            self.compress_with_ctx(arr, compress_ctx.fresh_root(), exec_ctx)
                        }
                    })
                    .transpose()?;

                Ok(VariantArray::try_new(core_storage, shredded)?.into_array())
            }
        }
    }

    /// Compresses a bool, primitive, decimal or string leaf with the best scheme.
    ///
    /// The winning scheme registers the leaf's validity itself. A leaf no scheme compresses keeps
    /// its values, and its validity bitmap is compressed on its own.
    fn compress_leaf(
        &self,
        leaf: Canonical,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        match self.choose_and_compress(leaf, None, compress_ctx.clone(), exec_ctx)? {
            Selection::Compressed(compressed) => Ok(compressed),
            Selection::Unchanged(array, null_count) => {
                let canonical = array.execute::<Canonical>(exec_ctx)?;
                Ok(self
                    .compress_leaf_validity(canonical, null_count, &compress_ctx, exec_ctx)?
                    .into_array())
            }
        }
    }

    /// The main scheme-selection entry point for a single leaf array.
    ///
    /// Filters allowed schemes by [`matches`] and exclusion rules, merges their [`stats_options`]
    /// into a single [`GenerateStatsOptions`], and picks the winner by estimated compression
    /// ratio.
    ///
    /// The winner's [`encode`] output has its registered children compressed by
    /// [`compress_encoded`](Self::compress_encoded).
    ///
    /// If a winner is found and its compressed output is actually smaller than the exact
    /// uncompressed size—or the winner is `default_scheme`, which is always accepted—that output
    /// is returned as [`Selection::Compressed`]. Otherwise, the original array is returned
    /// as [`Selection::Unchanged`], and the caller decides whether it is a valid result: it is for
    /// leaf arrays, but not for arrays like extensions whose children have yet to be compressed.
    ///
    /// Empty, all-null, and constant arrays are handled by the compressor itself before any
    /// scheme evaluation (constant detection is skipped while compressing samples).
    ///
    /// [`matches`]: Scheme::matches
    /// [`stats_options`]: Scheme::stats_options
    /// [`encode`]: Scheme::encode
    fn choose_and_compress(
        &self,
        canonical: Canonical,
        default_scheme: Option<&'static dyn Scheme>,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Selection> {
        let mut eligible_schemes: Vec<&'static dyn Scheme> = self
            .schemes
            .iter()
            .copied()
            .filter(|s| s.matches(&canonical) && !self.is_excluded(*s, &compress_ctx))
            .collect();
        if let Some(default) = default_scheme {
            eligible_schemes.push(default);
        }

        let array: ArrayRef = canonical.into();

        if array.is_empty() {
            return Ok(Selection::Unchanged(array, None));
        }

        if self.allow_constant && array.all_invalid(exec_ctx)? {
            return Ok(Selection::Compressed(
                ConstantArray::new(Scalar::null(array.dtype().clone()), array.len()).into_array(),
            ));
        }

        // Constant detection is built into the compressor: a constant leaf always short-circuits
        // scheme selection. Samples are exempt because a constant sample does not imply that the
        // full array is constant. Valid nested arrays are never folded into Protobuf
        // `ConstantArray`; multi-row all-valid constant nested arrays instead compress one row
        // structurally and repeat it with `Dict`.
        //
        // Compare valid values directly so even nullable constants avoid distinct-value counting.
        if self.allow_constant && !compress_ctx.is_sample() {
            if !array.dtype().is_nested()
                && constant::is_constant_for_compression(&array, self.allow_masked, exec_ctx)?
            {
                let compressed = constant::compress_as_constant(
                    array.clone(),
                    |validity, exec_ctx| self.resolve_validity(validity, &compress_ctx, exec_ctx),
                    exec_ctx,
                )?;
                // The constant encoding hands the array back when it is not smaller.
                return Ok(if ArrayRef::ptr_eq(&compressed, &array) {
                    Selection::Unchanged(array, None)
                } else {
                    Selection::Compressed(compressed)
                });
            }

            if let Some(dict) =
                self.try_compress_constant_nested(&array, &compress_ctx, exec_ctx)?
            {
                return Ok(Selection::Compressed(dict));
            }
        }

        // A scheme competes against the bytes the rows reference, not dead bytes in the buffers.
        let before_nbytes = exact_uncompressed_size(&array, exec_ctx)?;

        let merged_opts = eligible_schemes
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let compress_ctx = compress_ctx.with_merged_stats_options(merged_opts);

        let data = ArrayAndStats::new(array, merged_opts);

        if eligible_schemes.is_empty() {
            return Ok(Selection::unchanged(data));
        }

        let Some(selected) = self.choose_best_scheme_with_output(
            &eligible_schemes,
            &data,
            compress_ctx.clone(),
            exec_ctx,
        )?
        else {
            return Ok(Selection::unchanged(data));
        };
        let winner = selected.scheme;
        let winner_estimate = selected.estimate;

        // Run the winning scheme's `encode` and compress the children it registers, unless an
        // estimate already produced its complete output. On failure, emit an ERROR event carrying
        // the scheme name and cascade history before propagating.
        let _winner_span = trace::winner_compress_span(winner.id(), before_nbytes).entered();
        let compressed = match selected.output {
            Some(compressed) => compressed,
            None => {
                let error_ctx = trace::enabled_error_context(&compress_ctx);
                self.compress_with_scheme(winner, &data, &compress_ctx, exec_ctx)
                    .inspect_err(|err| {
                        // NB: this is the only way we can tell which scheme panicked / bailed on
                        // their data, especially for third-party schemes where the error site may
                        // not carry any compressor context.
                        trace::scheme_compress_failed(
                            winner.id(),
                            before_nbytes,
                            error_ctx.as_ref(),
                            err,
                        );
                    })?
            }
        };

        // The winner was picked on estimates. A trial output is measured, so it wins when smaller.
        let compressed = match data.get::<TrialOutput>() {
            Some(trial) if trial.array.nbytes() < compressed.nbytes() => trial.array.clone(),
            _ => compressed,
        };

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);

        let accepted = after_nbytes < before_nbytes
            || default_scheme.is_some_and(|default| winner.id() == default.id());

        trace::record_winner_compress_result(
            after_nbytes,
            winner_estimate.trace_ratio(),
            actual_ratio,
            accepted,
        );

        if accepted {
            Ok(Selection::Compressed(compressed))
        } else {
            Ok(Selection::unchanged(data))
        }
    }
}

impl CascadingCompressor {
    /// Compresses a `FixedSizeList` densely by compressing its elements from a fresh root context
    /// (preserving sampling mode) and resolving its validity.
    fn compress_fsl_dense(
        &self,
        fsl_array: &FixedSizeListArray,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compressed_elems =
            self.compress_with_ctx(fsl_array.elements(), compress_ctx.fresh_root(), exec_ctx)?;
        Ok(FixedSizeListArray::try_new(
            compressed_elems,
            fsl_array.list_size(),
            self.resolve_validity_with_len(
                fsl_array.validity()?,
                fsl_array.len(),
                compress_ctx,
                exec_ctx,
            )?,
            fsl_array.len(),
        )?
        .into_array())
    }

    /// Compresses an `Extension` by compressing its storage array from a fresh root context
    /// (preserving sampling mode).
    fn compress_extension_storage(
        &self,
        ext_array: &ExtensionArray,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compressed_storage = self.compress_with_ctx(
            ext_array.storage_array(),
            compress_ctx.fresh_root(),
            exec_ctx,
        )?;
        Ok(ExtensionArray::new(ext_array.ext_dtype().clone(), compressed_storage).into_array())
    }

    /// Estimates `scheme`'s compression ratio by compressing the shared sample of `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if sampling or compressing the sample fails.
    pub fn estimate_with_sample(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<EstimateScore> {
        super::estimate_compression_ratio_with_sampling(self, scheme, data, compress_ctx, exec_ctx)
    }

    /// Compresses `data` with `scheme`: runs its [`encode`](Scheme::encode) and compresses the
    /// children it registers, or calls its deprecated [`compress`](Scheme::compress) when `encode`
    /// falls back to it. An estimate that already stored the scheme's complete output as a
    /// [`TrialOutput`] is reused.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding or compressing a child fails.
    pub(crate) fn compress_with_scheme(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if let Some(trial) = data.get::<TrialOutput>()
            && trial.scheme == scheme.id()
        {
            return Ok(trial.array.clone());
        }
        let encoded = scheme.encode(data, compress_ctx, exec_ctx)?;
        if encoded.is_uses_compress() {
            // The scheme compresses its children, and any validity it stores, itself.
            #[expect(deprecated, reason = "the fallback for schemes not yet on `encode`")]
            return scheme.compress(self, data, compress_ctx.clone(), exec_ctx);
        }
        self.compress_encoded(scheme.id(), encoded, compress_ctx, exec_ctx)
    }

    /// Folds a multi-row, all-valid constant nested array into a `Dict` over one structurally
    /// compressed row when that representation is smaller than the uncompressed bytes.
    fn try_compress_constant_nested(
        &self,
        array: &ArrayRef,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().is_nested()
            || array.len() <= 1
            || !supports_is_constant(array.dtype())
            || !array.all_valid(exec_ctx)?
            || !is_constant(array, exec_ctx)?
        {
            return Ok(None);
        }

        let before_nbytes = exact_uncompressed_size(array, exec_ctx)?;
        let row = self.compress_with_ctx(&array.slice(0..1)?, compress_ctx.clone(), exec_ctx)?;
        // Use `u64` codes rather than `u8` so `0.54.0` readers do not overflow narrow code types
        // when gathering wide `FixedSizeList` values.
        let codes = ConstantArray::new(
            Scalar::primitive(0u64, Nullability::NonNullable),
            array.len(),
        )
        .into_array();
        let dict = DictArray::try_new(codes.clone(), row.clone())?.into_array();
        if dict.nbytes() >= before_nbytes {
            return Ok(None);
        }

        let row = detach_buffers(row)?;

        Ok(Some(DictArray::try_new(codes, row)?.into_array()))
    }
}

/// Recursively copies every host buffer in `array` and its child slots into fresh allocations so
/// a folded 1-row dictionary value does not pin the multi-row input's backing buffers.
fn detach_buffers(array: ArrayRef) -> VortexResult<ArrayRef> {
    if array.is::<Constant>() {
        return Ok(array);
    }

    let raw_slots = array.slots();
    let with_slots = if raw_slots.iter().any(Option::is_some) {
        let slots = raw_slots
            .iter()
            .map(|slot| slot.as_ref().cloned().map(detach_buffers).transpose())
            .collect::<VortexResult<Vec<_>>>()?;

        // SAFETY: `slots` preserves each slot's presence, dtype, and length because
        // `detach_buffers` only replaces backing buffers with identical bytes.
        unsafe { array.with_slots(slots.into())? }
    } else {
        array
    };

    let raw_buffers = with_slots.buffer_handles();
    if raw_buffers.is_empty() {
        return Ok(with_slots);
    }

    let buffers = raw_buffers
        .into_iter()
        .map(|handle| {
            let alignment = handle.alignment();
            let host = handle.try_into_host_sync()?;
            Ok(BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                host.as_slice(),
                alignment,
            )))
        })
        .collect::<VortexResult<Vec<_>>>()?;

    // Encodings whose exposed buffers are synthesized from owned metadata rather than runtime
    // backing buffers (for example, `Sparse`'s fill value) reject `with_buffers`; their child
    // slots are already detached in `with_slots`.
    // SAFETY: `buffers` preserves each buffer's exact byte contents and alignment via
    // `ByteBuffer::copy_from_aligned`.
    Ok(unsafe { with_slots.clone().with_buffers(buffers) }.unwrap_or(with_slots))
}

/// The bytes `array`'s rows use once canonical, read from the exact statistic the writer caches
/// on each chunk and computed otherwise. A dtype that cannot be measured, such as variant, is
/// sized by the bytes it holds.
pub(crate) fn exact_uncompressed_size(
    array: &ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<u64> {
    if !UncompressedSizeInBytes::supports_dtype(array.dtype()) {
        return Ok(array.nbytes());
    }
    let size = uncompressed_size_in_bytes(array, exec_ctx)?;
    u64::try_from(size).map_err(|e| vortex_err!("uncompressed size does not fit in u64: {e}"))
}
