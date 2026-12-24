// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Core cascading compression flow.

use std::fmt;
use std::sync::Arc;

use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::ConstantArray;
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
use super::NodeState;
use super::ROOT_SCHEME_ID;
use super::SharedState;
use super::compression_ratio;
use super::constant;
use super::ratio_within;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::scheme::StateUpdate;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;
use crate::trace;

/// A complete compressed output that a scheme produced while estimating its ratio.
///
/// An estimate callback may store one in its [`ArrayAndStats`]. Its size is a measurement, while
/// the winning scheme was picked on an estimate, so the compressor keeps the trial output
/// whenever it is smaller than what the winner actually produced.
#[derive(Clone)]
pub(crate) struct TrialOutput {
    /// The scheme that produced the output.
    pub(crate) scheme: SchemeId,
    /// The compressed array.
    pub(crate) array: ArrayRef,
    /// Optional updated per-node and write-scoped global state returned if this trial output wins.
    pub(crate) state: StateUpdate,
}

impl fmt::Debug for TrialOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrialOutput")
            .field("scheme", &self.scheme)
            .field("array", &self.array)
            .finish_non_exhaustive()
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

/// The outcome of [`CascadingCompressor::select_and_compress_fresh`].
enum FreshOutcome {
    /// A scheme produced an accepted compressed array.
    Compressed {
        /// The compressed output array.
        array: ArrayRef,
        /// The winning scheme's identifier.
        winner_id: SchemeId,
        /// Optional updated per-node and write-scoped global state to commit once accepted.
        state: StateUpdate,
    },
    /// No scheme beat the input.
    Unchanged {
        /// The original uncompressed array.
        array: ArrayRef,
        /// Cached null count from statistics, if computed.
        null_count: Option<u32>,
    },
}

impl CascadingCompressor {
    /// Compresses an array using cascading adaptive compression.
    ///
    /// First canonicalizes and compacts the array, then applies optimal compression schemes.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    #[expect(
        clippy::same_name_method,
        reason = "inherent method so callers do not need Compressor in scope"
    )]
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
        mut compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if self.plan_reuse.is_some() && !compress_ctx.is_estimating() {
            if compress_ctx.node().is_none() {
                compress_ctx = compress_ctx.with_node(Arc::clone(&self.root));
            }
            if compress_ctx.shared().is_none() {
                compress_ctx = compress_ctx.with_shared(Arc::clone(&self.shared));
            }
        }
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
                    .enumerate()
                    .map(|(idx, field)| {
                        self.compress_with_ctx(
                            field,
                            compress_ctx.structural_child(ROOT_SCHEME_ID, idx),
                            exec_ctx,
                        )
                    })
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
                    compress_ctx.structural_child(ROOT_SCHEME_ID, 0),
                    exec_ctx,
                )?;
                let children = union_array
                    .iter_children()
                    .enumerate()
                    .map(|(idx, child)| {
                        self.compress_with_ctx(
                            child,
                            compress_ctx.structural_child(ROOT_SCHEME_ID, idx + 1),
                            exec_ctx,
                        )
                    })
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
                let (storage_compressor, storage_ctx) = match &self.variant_storage {
                    Some(vs) => {
                        let mut ctx = CompressorContext::new();
                        if compress_ctx.is_sample() {
                            ctx = ctx.with_sampling();
                        } else if compress_ctx.is_trial() {
                            ctx = ctx.with_trial();
                        } else if compress_ctx.is_estimating() {
                            ctx = ctx.with_estimating();
                        } else if vs.plan_reuse.is_some() {
                            ctx = ctx
                                .with_node(Arc::clone(&vs.root))
                                .with_shared(Arc::clone(&vs.shared));
                        }
                        (vs.as_ref(), ctx)
                    }
                    None => (self, compress_ctx.structural_child(ROOT_SCHEME_ID, 0)),
                };
                let core_storage = storage_compressor.compress_physical_slots(
                    &core_storage,
                    &storage_ctx,
                    exec_ctx,
                )?;
                let shredded = variant_array
                    .shredded()
                    .map(|arr| {
                        let shredded_ctx = compress_ctx.structural_child(ROOT_SCHEME_ID, 1);
                        // Avoid stack-overflow for variant shredded values
                        if arr.is::<Variant>() {
                            self.compress_physical_slots(arr, &shredded_ctx, exec_ctx)
                        } else {
                            self.compress_with_ctx(arr, shredded_ctx, exec_ctx)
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
    fn choose_and_compress<'a>(
        &'a self,
        canonical: Canonical,
        default_scheme: Option<&'a (dyn Scheme + 'static)>,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Selection> {
        let node = compress_ctx.node().cloned();
        let mut eligible_schemes: Vec<&(dyn Scheme + 'static)> = self
            .schemes
            .iter()
            .map(Arc::as_ref)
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

        if eligible_schemes.is_empty() {
            return Ok(Selection::Unchanged(array, None));
        }

        if let (Some(options), Some(node)) = (self.plan_reuse, node.as_ref()) {
            let chunk_index = node.next_chunk_index();
            let compress_ctx = compress_ctx.with_chunk_index(chunk_index);
            let array_dtype = array.dtype().clone();

            if let Some(plan) = node.plan()
                && plan.dtype == array_dtype
                && let Some(&winner) = eligible_schemes.iter().find(|s| s.id() == plan.winner)
                && let Ok(Some((replayed, replayed_state))) = self.try_replay_scheme(
                    winner,
                    &array,
                    before_nbytes,
                    default_scheme,
                    &compress_ctx,
                    exec_ctx,
                )
            {
                let replayed_ratio = compression_ratio(before_nbytes, replayed.nbytes());
                let challenge_due = options
                    .challenge_after()
                    .is_some_and(|limit| plan.replays >= limit);
                if !challenge_due
                    && ratio_within(
                        replayed_ratio,
                        plan.baseline_ratio,
                        options.max_ratio_deviation(),
                    )
                {
                    commit_state(node, compress_ctx.shared(), winner.id(), replayed_state);
                    node.record_replay(&array_dtype, winner.id());
                    return Ok(Selection::Compressed(replayed));
                }

                // Drift or scheduled challenge: run fresh selection and keep the smaller output.
                if let FreshOutcome::Compressed {
                    array: fresh,
                    winner_id,
                    state,
                } = self.select_and_compress_fresh(
                    &eligible_schemes,
                    array,
                    before_nbytes,
                    default_scheme,
                    compress_ctx.clone().with_replay(false),
                    exec_ctx,
                )? && fresh.nbytes() < replayed.nbytes()
                {
                    commit_state(node, compress_ctx.shared(), winner_id, state);
                    node.record_winner(
                        array_dtype,
                        winner_id,
                        compression_ratio(before_nbytes, fresh.nbytes()),
                    );
                    return Ok(Selection::Compressed(fresh));
                }

                commit_state(node, compress_ctx.shared(), winner.id(), replayed_state);
                node.record_winner(array_dtype, winner.id(), replayed_ratio);
                return Ok(Selection::Compressed(replayed));
            }

            let shared = compress_ctx.shared().cloned();
            return match self.select_and_compress_fresh(
                &eligible_schemes,
                array,
                before_nbytes,
                default_scheme,
                compress_ctx.with_replay(false),
                exec_ctx,
            )? {
                FreshOutcome::Compressed {
                    array,
                    winner_id,
                    state,
                } => {
                    commit_state(node, shared.as_ref(), winner_id, state);
                    node.record_winner(
                        array_dtype,
                        winner_id,
                        compression_ratio(before_nbytes, array.nbytes()),
                    );
                    Ok(Selection::Compressed(array))
                }
                FreshOutcome::Unchanged { array, null_count } => {
                    Ok(Selection::Unchanged(array, null_count))
                }
            };
        }

        match self.select_and_compress_fresh(
            &eligible_schemes,
            array,
            before_nbytes,
            default_scheme,
            compress_ctx,
            exec_ctx,
        )? {
            FreshOutcome::Compressed { array, .. } => Ok(Selection::Compressed(array)),
            FreshOutcome::Unchanged { array, null_count } => {
                Ok(Selection::Unchanged(array, null_count))
            }
        }
    }

    /// Directly replays `scheme` without estimating sibling schemes, returning `Ok(None)` if
    /// `scheme` skips or does not shrink `array` (unless it is `default_scheme`).
    fn try_replay_scheme(
        &self,
        scheme: &(dyn Scheme + 'static),
        array: &ArrayRef,
        before_nbytes: u64,
        default_scheme: Option<&(dyn Scheme + 'static)>,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(ArrayRef, StateUpdate)>> {
        let opts = scheme.stats_options();
        let data = ArrayAndStats::new(array.clone(), opts);
        let node_state = compress_ctx
            .node()
            .and_then(|node| node.scheme_state(scheme.id()));
        let global_state = compress_ctx
            .shared()
            .and_then(|shared| shared.scheme_state(scheme.id()));
        let replay_ctx = compress_ctx
            .clone()
            .with_merged_stats_options(opts)
            .with_replay(true)
            .with_scheme_states(scheme.id(), node_state, global_state);

        let usable = match scheme.expected_compression_ratio(&data, replay_ctx.clone(), exec_ctx) {
            CompressionEstimate::Verdict(EstimateVerdict::Skip) => false,
            CompressionEstimate::Verdict(_)
            | CompressionEstimate::Deferred(DeferredEstimate::Sample) => true,
            CompressionEstimate::Deferred(DeferredEstimate::Callback(callback)) => !matches!(
                callback(self, &data, None, replay_ctx.clone(), exec_ctx)?,
                EstimateVerdict::Skip
            ),
        };
        if !usable {
            return Ok(None);
        }

        let (compressed, next_state) =
            self.compress_with_scheme_state(scheme, &data, &replay_ctx, exec_ctx)?;
        let accepted = compressed.nbytes() < before_nbytes
            || default_scheme.is_some_and(|default| default.id() == scheme.id());
        Ok(accepted.then_some((compressed, next_state)))
    }

    /// Evaluates all `eligible_schemes` via ratio estimation/sampling and encodes with the winner.
    fn select_and_compress_fresh(
        &self,
        eligible_schemes: &[&(dyn Scheme + 'static)],
        array: ArrayRef,
        before_nbytes: u64,
        default_scheme: Option<&(dyn Scheme + 'static)>,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<FreshOutcome> {
        let merged_opts = eligible_schemes
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let compress_ctx = compress_ctx.with_merged_stats_options(merged_opts);
        let data = ArrayAndStats::new(array, merged_opts);

        let Some(selected) = self.choose_best_scheme_with_output(
            eligible_schemes,
            &data,
            compress_ctx.clone(),
            exec_ctx,
        )?
        else {
            let null_count = data.cached_null_count();
            return Ok(FreshOutcome::Unchanged {
                array: data.into_array(),
                null_count,
            });
        };
        let winner = selected.scheme;
        let winner_estimate = selected.estimate;

        let _winner_span = trace::winner_compress_span(winner.id(), before_nbytes).entered();
        let (compressed, state) = match selected.output {
            Some(output) => (output.array, output.state),
            None => {
                let winner_node_state = compress_ctx
                    .node()
                    .and_then(|node| node.scheme_state(winner.id()));
                let winner_global_state = compress_ctx
                    .shared()
                    .and_then(|shared| shared.scheme_state(winner.id()));
                let winner_ctx = compress_ctx.clone().with_scheme_states(
                    winner.id(),
                    winner_node_state,
                    winner_global_state,
                );
                let error_ctx = trace::enabled_error_context(&winner_ctx);
                self.compress_with_scheme_state(winner, &data, &winner_ctx, exec_ctx)
                    .inspect_err(|err| {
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
        let (compressed, winner_id, state) = match data.get::<TrialOutput>() {
            Some(trial) if trial.array.nbytes() < compressed.nbytes() => {
                (trial.array.clone(), trial.scheme, trial.state.clone())
            }
            _ => (compressed, winner.id(), state),
        };

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);

        let accepted = after_nbytes < before_nbytes
            || default_scheme.is_some_and(|default| winner_id == default.id());

        trace::record_winner_compress_result(
            after_nbytes,
            winner_estimate.trace_ratio(),
            actual_ratio,
            accepted,
        );

        if accepted {
            Ok(FreshOutcome::Compressed {
                array: compressed,
                winner_id,
                state,
            })
        } else {
            let null_count = data.cached_null_count();
            Ok(FreshOutcome::Unchanged {
                array: data.into_array(),
                null_count,
            })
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
        let compressed_elems = self.compress_with_ctx(
            fsl_array.elements(),
            compress_ctx.structural_child(ROOT_SCHEME_ID, 0),
            exec_ctx,
        )?;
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
            compress_ctx.structural_child(ROOT_SCHEME_ID, 0),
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
    #[cfg(test)]
    pub(crate) fn compress_with_scheme(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.compress_with_scheme_state(scheme, data, compress_ctx, exec_ctx)
            .map(|(array, _)| array)
    }

    /// Compresses `data` with `scheme` and returns any pending per-node or write-scoped global
    /// state updates attached via [`Encoded::with_state`](crate::scheme::Encoded::with_state) or
    /// [`Encoded::with_global_state`](crate::scheme::Encoded::with_global_state).
    pub(crate) fn compress_with_scheme_state(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, StateUpdate)> {
        if let Some(trial) = data.get::<TrialOutput>()
            && trial.scheme == scheme.id()
        {
            return Ok((trial.array.clone(), trial.state.clone()));
        }
        let encoded = scheme.encode(data, compress_ctx, exec_ctx)?;
        if encoded.is_uses_compress() {
            // The scheme compresses its children, and any validity it stores, itself.
            #[expect(deprecated, reason = "the fallback for schemes not yet on `encode`")]
            let array = scheme.compress(self, data, compress_ctx.clone(), exec_ctx)?;
            return Ok((array, StateUpdate::default()));
        }
        self.compress_encoded_with_state(scheme.id(), encoded, compress_ctx, exec_ctx)
    }
}

/// Commits any winning per-node and write-scoped global state updates for `winner_id`.
fn commit_state(
    node: &NodeState,
    shared: Option<&Arc<SharedState>>,
    winner_id: SchemeId,
    state: StateUpdate,
) {
    if let Some(node_state) = state.node {
        node.set_scheme_state(winner_id, node_state);
    }
    if let Some(global_state) = state.global
        && let Some(shared) = shared
    {
        shared.set_scheme_state(winner_id, global_state);
    }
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
