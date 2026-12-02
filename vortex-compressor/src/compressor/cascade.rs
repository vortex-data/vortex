// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Core cascading compression flow.

use std::sync::Arc;

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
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
use vortex_array::scalar::Scalar;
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
/// whenever the winner's actual size exceeds [`override_above_nbytes`](Self::override_above_nbytes).
#[derive(Debug, Clone)]
pub(crate) struct TrialOutput {
    /// The scheme that produced the output.
    pub(crate) scheme: SchemeId,
    /// The compressed array.
    pub(crate) array: ArrayRef,
    /// Minimum winner `nbytes` strictly above which `array` replaces a different winning scheme.
    ///
    /// Equals `array.nbytes()` for unpenalized trials (such as variable-width dictionaries), or a
    /// higher threshold when the trial scheme requires an indirection/patch margin over flat
    /// encodings.
    pub(crate) override_above_nbytes: u64,
    /// Whether winning via this trial output should also encode and measure the eligible
    /// runner-up on the full array before keeping `array`.
    ///
    /// Enabled for root numeric dictionaries (outside sampling and nested runner-up checks) so a
    /// rival whose sample or span estimate understated its full-array compression gets a symmetric
    /// measured-vs-measured comparison.
    pub(crate) verify_runner_up: bool,
}

/// Per-site collection of cached [`TrialOutput`]s keyed by [`SchemeId`], so multiple trial
/// callbacks can cache compressed outputs on the same [`ArrayAndStats`] without clobbering one
/// another.
#[derive(Debug, Default)]
pub(crate) struct TrialOutputs {
    /// Cached trial outputs in insertion order (typically 1–2 entries per site).
    entries: parking_lot::Mutex<Vec<TrialOutput>>,
}

impl TrialOutputs {
    /// Inserts `trial` if no output for `trial.scheme` is cached yet.
    pub(crate) fn insert(&self, trial: TrialOutput) {
        let mut guard = self.entries.lock();
        if !guard.iter().any(|existing| existing.scheme == trial.scheme) {
            guard.push(trial);
        }
    }

    /// Returns a clone of the cached [`TrialOutput`] for `scheme`, if present.
    pub(crate) fn get(&self, scheme: SchemeId) -> Option<TrialOutput> {
        self.entries
            .lock()
            .iter()
            .find(|existing| existing.scheme == scheme)
            .cloned()
    }

    /// Returns the best cached [`TrialOutput`] from a scheme other than `exclude_scheme` whose
    /// [`override_above_nbytes`](TrialOutput::override_above_nbytes) is strictly below
    /// `winner_nbytes`, ranked by `(override_above_nbytes, array.nbytes())` so penalized trials do
    /// not displace unpenalized trials with a lower effective threshold.
    pub(crate) fn best_override(
        &self,
        exclude_scheme: SchemeId,
        winner_nbytes: u64,
    ) -> Option<TrialOutput> {
        self.entries
            .lock()
            .iter()
            .filter(|t| t.scheme != exclude_scheme && winner_nbytes > t.override_above_nbytes)
            .min_by_key(|t| (t.override_above_nbytes, t.array.nbytes()))
            .cloned()
    }
}

/// Maximum `winner_ratio / rival_ratio` gap for which `verify_runner_up` speculatively encodes
/// the runner-up on the full array. Above this factor the trial scheme won by a landslide and the
/// runner-up cannot plausibly close the gap.
const MAX_RUNNER_UP_VERIFY_RATIO_GAP: f64 = 4.0;

impl TrialOutput {
    /// Creates an unpenalized trial output that replaces any strictly larger winner.
    pub(crate) fn unpenalized(scheme: SchemeId, array: ArrayRef) -> Self {
        let override_above_nbytes = array.nbytes();
        Self {
            scheme,
            array,
            override_above_nbytes,
            verify_runner_up: false,
        }
    }

    /// Creates a trial output that replaces a different winner only when the winner's actual
    /// byte size strictly exceeds `override_above_nbytes`, optionally verifying the runner-up on
    /// the full array when this trial wins selection.
    pub(crate) fn with_override_threshold(
        scheme: SchemeId,
        array: ArrayRef,
        override_above_nbytes: u64,
        verify_runner_up: bool,
    ) -> Self {
        Self {
            scheme,
            array,
            override_above_nbytes,
            verify_runner_up,
        }
    }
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
                if list_view_array.is_zero_copy_to_list() || list_view_array.elements().is_empty() {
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
        // full array is constant.
        //
        // Compare valid values directly so even nullable constants avoid distinct-value counting.
        if self.allow_constant
            && !compress_ctx.is_sample()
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

        // A scheme competes against the bytes the rows reference, not dead bytes in the buffers.
        let before_nbytes = exact_uncompressed_size(&array, exec_ctx)?;

        let merged_opts = eligible_schemes
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let peer_schemes: Arc<[SchemeId]> = eligible_schemes.iter().map(|s| s.id()).collect();
        let compress_ctx = compress_ctx
            .with_merged_stats_options(merged_opts)
            .with_peer_schemes(peer_schemes);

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
        let winner_span = trace::winner_compress_span(winner.id(), before_nbytes);
        let winner_compressed = {
            let _enter = winner_span.enter();
            match selected.output {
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
            }
        };

        // The winner was picked on estimates. A trial output is measured, so it wins when the
        // winner's actual output exceeds the trial's override threshold. Conversely, when a trial
        // scheme with runner-up verification won on a measured trial while the eligible runner-up
        // only had an estimate within `MAX_RUNNER_UP_VERIFY_RATIO_GAP`, measure the runner-up too
        // (with nested verification disabled) so an understated estimate cannot lose to a larger
        // trial output.
        let (compressed, final_scheme, replaced_winner) = if let Some(trial) =
            data.trial_output_for(winner.id())
            && trial.verify_runner_up
            && !compress_ctx.is_sample()
            && !compress_ctx.in_runner_up_check()
            && default_scheme.is_none()
        {
            let mut best_rival: Option<(ArrayRef, SchemeId, u64)> = None;
            if let Some(winner_ratio) = winner_estimate.trace_ratio() {
                for (rival, rival_score) in selected.runner_ups.into_iter().flatten() {
                    let Some(rival_ratio) = rival_score.finite_ratio() else {
                        continue;
                    };
                    if rival_ratio <= 0.0
                        || winner_ratio > rival_ratio * MAX_RUNNER_UP_VERIFY_RATIO_GAP
                    {
                        continue;
                    }
                    let rival_ctx = compress_ctx.clone().without_runner_up_verification();
                    let rival_compressed = {
                        let _eval_span = trace::scheme_eval_span(rival.id()).entered();
                        let error_ctx = trace::enabled_error_context(&rival_ctx);
                        self.compress_with_scheme(rival, &data, &rival_ctx, exec_ctx)
                            .inspect_err(|err| {
                                trace::scheme_compress_failed(
                                    rival.id(),
                                    before_nbytes,
                                    error_ctx.as_ref(),
                                    err,
                                );
                            })?
                    };
                    let rival_nbytes = rival_compressed.nbytes();
                    // A rival whose full-array encode itself cascaded into a dictionary (such as
                    // patched `ALP(IntDict)` or `RunEnd(ends, Dict)`) already pays dictionary
                    // indirection, so it does not receive the flat-encoding handicap and must be
                    // strictly smaller than the root trial dictionary.
                    let rival_beats_trial = if contains_dict(&rival_compressed) {
                        rival_nbytes < trial.array.nbytes()
                    } else {
                        rival_nbytes <= trial.override_above_nbytes
                    };
                    if rival_nbytes < before_nbytes
                        && rival_beats_trial
                        && best_rival
                            .as_ref()
                            .is_none_or(|(_, _, best_bytes)| rival_nbytes < *best_bytes)
                    {
                        best_rival = Some((rival_compressed, rival.id(), rival_nbytes));
                    }
                }
            }
            if let Some((rival_compressed, rival_id, _)) = best_rival {
                let winner_nbytes = winner_compressed.nbytes();
                let winner_actual_ratio =
                    (winner_nbytes != 0).then(|| before_nbytes as f64 / winner_nbytes as f64);
                let _enter = winner_span.enter();
                trace::record_winner_compress_result(
                    winner_nbytes,
                    winner_estimate.trace_ratio(),
                    winner_actual_ratio,
                    false,
                );
                (rival_compressed, rival_id, true)
            } else {
                (winner_compressed, winner.id(), false)
            }
        } else if let Some(trial) =
            data.best_overriding_trial(winner.id(), winner_compressed.nbytes())
        {
            let winner_nbytes = winner_compressed.nbytes();
            let winner_actual_ratio =
                (winner_nbytes != 0).then(|| before_nbytes as f64 / winner_nbytes as f64);
            let _enter = winner_span.enter();
            trace::record_winner_compress_result(
                winner_nbytes,
                winner_estimate.trace_ratio(),
                winner_actual_ratio,
                false,
            );
            (trial.array, trial.scheme, true)
        } else {
            (winner_compressed, winner.id(), false)
        };

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);

        let accepted = after_nbytes < before_nbytes
            || default_scheme.is_some_and(|default| final_scheme == default.id());

        if replaced_winner {
            let _override_span = trace::winner_compress_span(final_scheme, before_nbytes).entered();
            trace::record_winner_compress_result(after_nbytes, None, actual_ratio, accepted);
        } else {
            let _enter = winner_span.enter();
            trace::record_winner_compress_result(
                after_nbytes,
                winner_estimate.trace_ratio(),
                actual_ratio,
                accepted,
            );
        }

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
        if let Some(trial) = data.trial_output_for(scheme.id()) {
            return Ok(trial.array);
        }
        let encoded = scheme.encode(data, compress_ctx, exec_ctx)?;
        if encoded.is_uses_compress() {
            // The scheme compresses its children, and any validity it stores, itself.
            #[expect(deprecated, reason = "the fallback for schemes not yet on `encode`")]
            return scheme.compress(self, data, compress_ctx.clone(), exec_ctx);
        }
        self.compress_encoded(scheme.id(), encoded, compress_ctx, exec_ctx)
    }
}

/// Returns `true` if `array` or any node in its subtree uses dictionary encoding.
fn contains_dict(array: &ArrayRef) -> bool {
    array.depth_first_traversal().any(|node| node.is::<Dict>())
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
