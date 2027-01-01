// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Everything a scheme author implements or receives: the [`Scheme`] trait, exclusion rules,
//! compression estimates, and the compression context.

mod ctx;
pub use ctx::CompressorContext;
pub use ctx::MAX_CASCADE;

mod encoded;
pub(crate) mod estimate;
mod exclusion;
mod state;
use std::fmt;
use std::fmt::Debug;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

pub use encoded::Child;
pub use encoded::ChildDecision;
pub use encoded::ChildKind;
pub use encoded::ChildPolicy;
pub use encoded::ChildRequest;
pub use encoded::Encoded;
pub use encoded::EncodedChildren;
pub use encoded::EncodedCtor;
pub use estimate::CompressionEstimate;
pub use estimate::DeferredEstimate;
pub use estimate::EstimateFn;
pub use estimate::EstimateScore;
pub use estimate::EstimateVerdict;
pub use exclusion::AncestorExclusion;
pub use exclusion::AncestorScope;
pub use exclusion::ChildSelection;
pub use exclusion::DescendantExclusion;
pub use state::SchemeState;
pub(crate) use state::train_and_encode;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::CascadingCompressor;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

/// Unique identifier for a compression scheme.
///
/// The only way to obtain a [`SchemeId`] is through [`SchemeExt::id()`], which is auto-implemented
/// for all [`Scheme`] types. There is no public constructor.
///
/// The only exception to this is for the compressor's synthetic `ROOT_SCHEME_ID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SchemeId {
    /// Only constructable within `vortex-compressor`.
    ///
    /// The only public way to obtain a [`SchemeId`] is through [`SchemeExt::id()`].
    pub(super) name: &'static str,
}

impl fmt::Display for SchemeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

// TODO(connor): Remove all default implemented methods.
/// A single compression encoding that the [`CascadingCompressor`] can select from.
///
/// The compressor evaluates every registered scheme whose [`matches`] returns `true` for a given
/// array, picks the one with the highest [`expected_compression_ratio`], and calls [`encode`] on
/// the winner.
///
/// One of the key features of the compressor in this crate is that schemes may "cascade": the
/// children of an encoding are compressed in turn, building up multiple encoding layers (e.g.
/// frame-of-reference and then bit-packing).
///
/// # Children
///
/// A scheme does not compress its children itself. [`encode`] returns an [`Encoded`], which lists
/// the children to compress, the children to keep as they are, and a constructor; the compressor
/// compresses the children and calls the constructor. Every child is compressed unless the scheme
/// explicitly keeps it, and a scheme that stores a validity registers it, so validity is
/// compressed too. In debug builds the compressor rejects a built array that holds a canonical
/// array the scheme did not register.
///
/// Each child compressed with [`Child::new`] gets a stable index, recorded with the scheme in the
/// cascade history. Exclusion rules refer to children by these indices.
///
/// No scheme may appear twice in a cascade (descendant) chain (enforced by the compressor). This
/// keeps the search space a tree.
///
/// # Exclusion rules
///
/// Schemes declare exclusion rules to prevent incompatible scheme combinations in the cascade
/// chain:
///
/// - [`descendant_exclusions`] (push): "exclude scheme X from my child Y's subtree." Used when the
///   declaring scheme knows about the excluded scheme.
/// - [`ancestor_exclusions`] (pull): "exclude me if ancestor X's child Y is above me." Used when
///   the declaring scheme knows about the ancestor.
///
/// We do this because different schemes will live in different crates, and we cannot know the
/// dependency direction ahead of time.
///
/// # Implementing a scheme
///
/// A scheme implements [`encode`]. The deprecated [`compress`], which compresses the children
/// itself, remains only for schemes written before `encode`.
///
/// [`expected_compression_ratio`] should return
/// `CompressionEstimate::Deferred(DeferredEstimate::Sample)` when a cheap heuristic is not
/// available, asking the compressor to estimate via sampling. Implementors should return an
/// immediate [`CompressionEstimate::Verdict`] when possible.
///
/// Schemes that need statistics that may be expensive to compute should override [`stats_options`]
/// to declare what they require. The compressor merges all eligible schemes' options before
/// generating stats, so each stat is always computed at most once for a given array.
///
/// A scheme implementation should be deterministic for a fixed input array and context. The
/// compressor uses scheme order for deterministic tie-breaking, so non-deterministic estimates make
/// compressed output harder to reproduce and compare.
///
/// Scheme instances are shared across writes, columns, and cascade nodes, so they should hold only
/// immutable configuration. A scheme that learns from the data, such as one with a symbol table,
/// implements [`train`](Scheme::train), and the compressor keeps what it learned.
///
/// [`scheme_name`]: Scheme::scheme_name
/// [`matches`]: Scheme::matches
/// [`encode`]: Scheme::encode
/// [`compress`]: Scheme::compress
/// [`expected_compression_ratio`]: Scheme::expected_compression_ratio
/// [`stats_options`]: Scheme::stats_options
/// [`descendant_exclusions`]: Scheme::descendant_exclusions
/// [`ancestor_exclusions`]: Scheme::ancestor_exclusions
pub trait Scheme: Debug + Send + Sync {
    /// The globally unique name for this scheme (e.g. `"vortex.int.bitpacking"`).
    fn scheme_name(&self) -> &'static str;

    /// Whether this scheme can compress the given canonical array.
    fn matches(&self, canonical: &Canonical) -> bool;

    /// The serialized IDs this scheme itself may write into its compressed output.
    ///
    /// Every declared ID must be permitted for the scheme to be used. Cascaded children are
    /// compressed by other schemes, which declare their own IDs, so only arrays constructed
    /// directly by [`encode`](Scheme::encode) belong here. Canonical arrays the scheme
    /// merely rearranges do not need to be declared.
    ///
    /// For most encodings this is the in-memory encoding ID. An encoding with several wire
    /// formats declares the wire IDs the scheme writes, which may differ from its in-memory ID.
    fn produced_encodings(&self) -> Vec<ArrayId>;

    /// Returns the variant of this scheme to use given which serialized IDs are `allowed`, or
    /// `None` to keep this scheme unchanged.
    ///
    /// A refined variant must share this scheme's [`SchemeId`]. Every ID the variant declares in
    /// [`produced_encodings`](Self::produced_encodings) must still be allowed for it to be used.
    fn refine(&self, _allowed: &dyn Fn(&ArrayId) -> bool) -> Option<Arc<dyn Scheme>> {
        None
    }

    /// Returns the stats generation options this scheme requires. The compressor merges all
    /// eligible schemes' options before generating stats so that a single stats pass satisfies
    /// every scheme.
    fn stats_options(&self) -> GenerateStatsOptions {
        GenerateStatsOptions::default()
    }

    /// The number of child arrays this scheme produces when cascading. Returns 0 for leaf
    /// schemes that produce a final encoded array.
    fn num_children(&self) -> usize {
        0
    }

    /// Schemes to exclude from specific children's subtrees (push direction).
    ///
    /// Each rule says: "when I cascade through child Y, do not use scheme X anywhere in that
    /// subtree." Only meaningful for schemes that register children with [`Child::new`].
    /// Structural container boundaries (such as structs, lists, list views, and maps) start a
    /// fresh root context for their children, offsets, and sizes, so exclusions do not cross them.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        Vec::new()
    }

    /// Ancestors that make this scheme ineligible (pull direction).
    ///
    /// Depending on [`AncestorExclusion::scope`], each rule says either "if ancestor X cascaded
    /// through child Y somewhere above me in the chain, do not try me"
    /// ([`AncestorScope::AnyAncestor`]) or "if ancestor X's child Y is my immediate parent, do
    /// not try me" ([`AncestorScope::DirectParent`]).
    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        Vec::new()
    }

    /// The bytes of `compressed` whose size does not grow with the number of rows, such as a
    /// trained symbol table or token dictionary.
    ///
    /// `compressed` is this scheme's own output for a sample. Compressing a sample pays for these
    /// bytes in full, while the full array spreads them over many more rows. The compressor
    /// therefore charges a sampled estimate only the share of these bytes that the sample makes up
    /// of the full array, so that a scheme with a large table is not ranked by a cost that
    /// vanishes at full size.
    ///
    /// The default is `0`, which charges the sample for every byte it produced.
    fn fixed_nbytes(&self, _compressed: &ArrayRef) -> u64 {
        0
    }

    /// Number of independent fixed-cost chunks the scheme writes for `data`, used to scale
    /// [`Scheme::fixed_nbytes`] from the sample to the full array.
    ///
    /// Defaults to `1` (a single fixed table paid once for the whole array). Schemes whose fixed
    /// metadata repeats per chunk of valid values (such as Pco's per-chunk tANS tables) return
    /// their physical chunk count from `data`'s validity so the estimator scales the sample's
    /// average per-chunk fixed overhead by physical chunks rather than logical rows.
    ///
    /// # Errors
    ///
    /// Returns an error if computing the chunk count (such as counting valid values) fails.
    fn fixed_nbytes_chunks(
        &self,
        _data: &ArrayAndStats,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<usize> {
        Ok(1)
    }

    /// Cheaply estimate the compression ratio for this scheme on the given array.
    ///
    /// This method should be fast and infallible. Any expensive or fallible work should be
    /// deferred to the compressor by returning
    /// `CompressionEstimate::Deferred(DeferredEstimate::Sample)` or
    /// `CompressionEstimate::Deferred(DeferredEstimate::Callback(...))`.
    ///
    /// The compressor will ask all schemes what their expected compression ratio is given the array
    /// and statistics. The scheme with the highest estimated ratio will then be applied to the
    /// entire array.
    ///
    /// [`CompressionEstimate::Verdict`] means the scheme already knows the terminal
    /// [`crate::scheme::EstimateVerdict`]. `CompressionEstimate::Deferred(DeferredEstimate::Sample)`
    /// asks the compressor to sample. `CompressionEstimate::Deferred(DeferredEstimate::Callback(...))`
    /// asks the compressor to run custom deferred work. Deferred callbacks must return a
    /// [`crate::scheme::EstimateVerdict`] directly, never another deferred request.
    ///
    /// Note that the compressor will also use this method when compressing samples, so some
    /// statistics that might hold for the samples may not hold for the entire array (e.g.,
    /// constancy). Implementations should check `ctx.is_sample` to make sure that they are
    /// returning the correct information.
    ///
    /// The compressor guarantees that empty and all-null arrays are handled before this method is
    /// called, so implementations may assume the array has at least one valid element. Outside of
    /// sample compression, the compressor also encodes constant arrays itself before evaluating
    /// schemes, so implementations only see constant arrays when `ctx.is_sample()` is `true`.
    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate;

    /// Encodes the array with this scheme, leaving its children for the compressor.
    ///
    /// Register every child of the result in [`Encoded::compress`], or in [`Encoded::keep`] to
    /// leave it uncompressed, and register the encoding's own validity with
    /// [`Encoded::with_validity`].
    ///
    /// Every scheme should implement this, except one that implements [`train`](Self::train), for
    /// which the default trains and encodes. For any other scheme the default makes the compressor
    /// call the deprecated [`compress`](Self::compress) instead, so that schemes written before
    /// `encode` keep working.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding fails.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Ok(
            match train_and_encode(self, data, compress_ctx, exec_ctx)? {
                Some((encoded, _)) => encoded,
                None => Encoded::uses_compress(),
            },
        )
    }

    /// Learns state from `data`, which may be a sample, or returns `None` if this scheme has none.
    ///
    /// A scheme with a symbol table, a dictionary, or learned bins implements this and
    /// [`encode_with`](Self::encode_with) instead of [`encode`](Self::encode). It only says how to
    /// train and how to encode. The compressor decides when to reuse the state: it keeps the state
    /// of the scheme that wins at a cascade position, and replays it on later chunks of the column
    /// until the compression ratio drifts or a challenge is due.
    ///
    /// # Errors
    ///
    /// Returns an error if training fails.
    fn train(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        Ok(None)
    }

    /// Encodes the array with `state` from [`train`](Self::train), leaving its children for the
    /// compressor as [`encode`](Self::encode) does.
    ///
    /// `state` may come from an earlier chunk with the same dtype. Returns `None` if it cannot
    /// represent `data`, for example because it has no code for one of the values. The compressor
    /// then trains again on `data`. State trained on `data` itself must be able to encode it.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding fails.
    fn encode_with(
        &self,
        _data: &ArrayAndStats,
        _state: &SchemeState,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        Ok(None)
    }

    /// Compresses the array using this scheme, compressing its children itself.
    ///
    /// The compressor calls this only for a scheme that does not implement
    /// [`encode`](Self::encode).
    ///
    /// # Errors
    ///
    /// Returns an error if compression fails. The default always returns an error, since the
    /// scheme then implements neither this nor `encode`.
    #[deprecated(
        note = "implement `Scheme::encode` instead, which leaves the children to the compressor"
    )]
    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_bail!(
            "scheme {} implements neither Scheme::encode nor Scheme::compress",
            self.scheme_name()
        )
    }
}

impl PartialEq for dyn Scheme {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for dyn Scheme {}

impl Hash for dyn Scheme {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id().hash(state);
    }
}

/// Extension trait providing [`id`](SchemeExt::id) for all [`Scheme`] implementors.
///
/// This trait is automatically implemented for every type that implements [`Scheme`]. Because the
/// blanket implementation covers all types, external crates cannot override `id()`.
pub trait SchemeExt: Scheme {
    /// Unique identifier derived from [`scheme_name`](Scheme::scheme_name).
    fn id(&self) -> SchemeId {
        SchemeId {
            name: self.scheme_name(),
        }
    }
}

impl<T: Scheme + ?Sized> SchemeExt for T {}

/// Converts a scheme value, static reference, or shared [`Arc`] into an `Arc<dyn Scheme>`.
pub trait IntoScheme {
    /// Converts `self` into a shared scheme handle.
    fn into_scheme(self) -> Arc<dyn Scheme>;
}

impl IntoScheme for Arc<dyn Scheme> {
    fn into_scheme(self) -> Arc<dyn Scheme> {
        self
    }
}

impl<S: Scheme + 'static> IntoScheme for Arc<S> {
    fn into_scheme(self) -> Arc<dyn Scheme> {
        self
    }
}

impl<S: Scheme + 'static> IntoScheme for S {
    fn into_scheme(self) -> Arc<dyn Scheme> {
        Arc::new(self)
    }
}

/// Wraps a `&'static dyn Scheme` reference as an owned [`Scheme`] for [`IntoScheme`].
#[derive(Debug, Clone, Copy)]
struct StaticScheme(&'static dyn Scheme);

impl IntoScheme for &'static dyn Scheme {
    fn into_scheme(self) -> Arc<dyn Scheme> {
        Arc::new(StaticScheme(self))
    }
}

impl Scheme for StaticScheme {
    fn scheme_name(&self) -> &'static str {
        self.0.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        self.0.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        self.0.produced_encodings()
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> Option<Arc<dyn Scheme>> {
        self.0.refine(allowed)
    }

    fn stats_options(&self) -> GenerateStatsOptions {
        self.0.stats_options()
    }

    fn num_children(&self) -> usize {
        self.0.num_children()
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        self.0.descendant_exclusions()
    }

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        self.0.ancestor_exclusions()
    }

    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        self.0.fixed_nbytes(compressed)
    }

    fn fixed_nbytes_chunks(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<usize> {
        self.0.fixed_nbytes_chunks(data, exec_ctx)
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        self.0
            .expected_compression_ratio(data, compress_ctx, exec_ctx)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        self.0.encode(data, compress_ctx, exec_ctx)
    }

    fn train(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        self.0.train(data, compress_ctx, exec_ctx)
    }

    fn encode_with(
        &self,
        data: &ArrayAndStats,
        state: &SchemeState,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        self.0.encode_with(data, state, compress_ctx, exec_ctx)
    }

    #[expect(deprecated, reason = "forwards deprecated compress fallback")]
    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.0.compress(compressor, data, compress_ctx, exec_ctx)
    }
}
