// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A configurable writer strategy for tabular data.
//!
//! [`TableStrategy`] is a *dispatcher*: it evaluates an ordered list of [`TableDispatch`] rules
//! against the dtype of each stream — defaulting to [`StructStrategy`] for structs and
//! [`VariantStrategy`] for Variants, with optional [`ListLayoutStrategy`] for lists — and falls
//! back to the configured leaf strategy when no rule matches. Structural writers dispatch their
//! children through the same strategy.
//!
//! The dispatcher also owns field-path overrides, letting callers force a specific leaf field —
//! at any depth — onto a custom strategy.

use std::sync::Arc;

use async_trait::async_trait;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::extension::ExtId;
use vortex_error::VortexResult;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::layouts::extension::ExtensionStrategy;
use crate::layouts::list::writer::ListLayoutStrategy;
use crate::layouts::struct_::StructStrategy;
use crate::layouts::variant::VariantStrategy;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;

type ListLayoutFactory = Arc<dyn Fn(ListLayoutStrategy) -> Arc<dyn LayoutStrategy> + Send + Sync>;

/// A dtype-based dispatch rule evaluated by [`TableStrategy`].
///
/// Rules are checked in order; the first rule returning `Some(strategy)` handles the stream,
/// and streams matched by no rule fall back to [`TableStrategy::leaf_strategy`].
pub trait TableDispatch: Send + Sync {
    /// Returns the [`LayoutStrategy`] for a stream of `dtype`, or `None` to try the next rule.
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>>;
}

impl<F> TableDispatch for F
where
    F: Fn(&DType, &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> + Send + Sync,
{
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> {
        self(dtype, table)
    }
}

struct StructDispatch;

impl TableDispatch for StructDispatch {
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> {
        dtype
            .is_struct()
            .then(|| Arc::new(table.struct_strategy()) as Arc<dyn LayoutStrategy>)
    }
}

struct VariantDispatch;

impl TableDispatch for VariantDispatch {
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> {
        if !dtype.is_variant() {
            return None;
        }
        // The stored struct goes back through a clean dispatcher without `variant_shredding`, so
        // its shredded child is split into columns while its residual core never re-enters the
        // shredding policy.
        let mut storage = table.descend_clean();
        storage.variant_shredding = None;
        let mut writer = VariantStrategy::new(Arc::new(storage), Arc::clone(&table.leaf));
        if let Some(policy) = &table.variant_shredding {
            writer = writer.with_shredding(Arc::clone(policy));
        }
        Some(Arc::new(writer))
    }
}

struct ExtensionDispatch(HashSet<ExtId>);

impl TableDispatch for ExtensionDispatch {
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> {
        let ext_dtype = dtype.as_extension_opt()?;
        if !self.0.contains(&ext_dtype.id()) || !ext_dtype.storage_dtype().is_struct() {
            return None;
        }

        Some(Arc::new(ExtensionStrategy::new(
            Arc::new(table.struct_strategy()),
            Arc::clone(&table.leaf),
        )))
    }
}

struct ListDispatch(ListLayoutFactory);

impl TableDispatch for ListDispatch {
    fn dispatch(&self, dtype: &DType, table: &TableStrategy) -> Option<Arc<dyn LayoutStrategy>> {
        if !dtype.is_list() {
            return None;
        }
        // The `elements` sub-column routes back through a clean descended dispatcher so nested
        // structs/lists recurse, while `offsets` and `validity` go straight to the leaf.
        //
        // List validity is not written with the struct validity strategy, which may collect the
        // whole column into one array: nested list validity has one row per parent element and
        // can grow to tens of megabytes. The leaf strategy chunks it like offsets.
        let list_layout = ListLayoutStrategy::default()
            .with_elements(Arc::new(table.descend_clean()))
            .with_offsets(Arc::clone(&table.leaf))
            .with_validity(Arc::clone(&table.leaf))
            .with_fallback(Arc::clone(&table.leaf));
        Some((self.0)(list_layout))
    }
}

/// A configurable strategy for writing nested tabular data, dispatching each (sub)stream through
/// an ordered list of [`TableDispatch`] rules before falling back to the leaf strategy.
///
/// Default dispatch rules (from [`Self::default_dispatchers`]):
/// - **struct** → [`StructStrategy`], with each field written by its override (if any) or by a
///   descended copy of this dispatcher.
/// - **Variant** → [`VariantStrategy`], which splits shredded chunks when the write permits
///   the Variant layout and otherwise uses the leaf strategy.
/// - **list** (opt-in via [`with_list_layout`][Self::with_list_layout] /
///   [`with_list_layout_factory`][Self::with_list_layout_factory]) → [`ListLayoutStrategy`].
/// - **struct-backed extension** (opt-in via [`with_extension_layout`][Self::with_extension_layout])
///   → [`ExtensionStrategy`], using [`StructStrategy`] for storage when the write permits the
///   extension layout and otherwise falling back to the leaf strategy.
/// - **anything else** → the leaf strategy.
///
/// Custom rules can be prepended with [`with_dispatcher`][Self::with_dispatcher] or replaced
/// wholesale with [`with_dispatchers`][Self::with_dispatchers].
pub struct TableStrategy {
    /// Schema policy for unshredded Variant columns, cleared inside a Variant's stored struct.
    variant_shredding: Option<Arc<dyn VariantShreddingPolicy>>,
    /// A set of field-path overrides, e.g. to force one column to be compact-compressed. Keys are
    /// paths relative to the level this dispatcher sits at.
    leaf_writers: HashMap<FieldPath, Arc<dyn LayoutStrategy>>,
    /// The writer for struct validity arrays, at any level of the tree.
    validity: Arc<dyn LayoutStrategy>,
    /// The fallback writer for streams matched by no [`TableDispatch`] rule.
    leaf: Arc<dyn LayoutStrategy>,
    /// Ordered dtype-dispatch rules tried before falling back to `leaf`.
    dispatchers: Vec<Arc<dyn TableDispatch>>,
}

impl TableStrategy {
    /// Returns the default dispatch rules: [`StructStrategy`] for structs and [`VariantStrategy`]
    /// for Variants.
    pub fn default_dispatchers() -> Vec<Arc<dyn TableDispatch>> {
        vec![Arc::new(StructDispatch), Arc::new(VariantDispatch)]
    }

    /// Create a new dispatcher with the given `validity` strategy and `fallback` leaf strategy and
    /// no overrides.
    ///
    /// Additional per-field overrides can be configured with
    /// [`with_field_writer`][Self::with_field_writer], and custom dtype rules with
    /// [`with_dispatcher`][Self::with_dispatcher].
    ///
    /// ## Example
    ///
    /// ```ignore
    /// # use std::sync::Arc;
    /// # use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
    /// # use vortex_layout::layouts::table::TableStrategy;
    ///
    /// // Build a write strategy that does not compress validity or any leaf fields.
    /// let flat = Arc::new(FlatLayoutStrategy::default());
    ///
    /// let strategy = TableStrategy::new(Arc::<FlatLayoutStrategy>::clone(&flat), Arc::<FlatLayoutStrategy>::clone(&flat));
    /// ```
    pub fn new(validity: Arc<dyn LayoutStrategy>, fallback: Arc<dyn LayoutStrategy>) -> Self {
        Self {
            variant_shredding: None,
            leaf_writers: Default::default(),
            validity,
            leaf: fallback,
            dispatchers: Self::default_dispatchers(),
        }
    }

    /// Add a custom write strategy for the given leaf field.
    ///
    /// ## Example
    ///
    /// ```ignore
    /// # use std::sync::Arc;
    /// # use vortex_array::dtype::{field_path, Field, FieldPath};
    /// # use vortex_btrblocks::BtrBlocksCompressor;
    /// # use vortex_layout::layouts::compressed::CompressingStrategy;
    /// # use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
    /// # use vortex_layout::layouts::table::TableStrategy;
    ///
    /// // A strategy for compressing data using the balanced BtrBlocks compressor.
    /// let compress =
    ///     CompressingStrategy::new(FlatLayoutStrategy::default(), BtrBlocksCompressor::from_session(&session));
    ///
    /// // Our combined strategy uses no compression for validity buffers, BtrBlocks compression
    /// // for most columns, and stores a nested binary column uncompressed (flat) because it
    /// // is pre-compressed or never filtered on.
    /// let strategy = TableStrategy::new(
    ///         Arc::new(FlatLayoutStrategy::default()),
    ///         Arc::new(compress),
    ///     )
    ///     .with_field_writer(
    ///         field_path!(request.body.bytes),
    ///         Arc::new(FlatLayoutStrategy::default()),
    ///     );
    /// ```
    pub fn with_field_writer(
        mut self,
        field_path: impl Into<FieldPath>,
        writer: Arc<dyn LayoutStrategy>,
    ) -> Self {
        self.leaf_writers
            .insert(self.validate_path(field_path.into()), writer);
        self
    }

    /// Set writers for several fields at once.
    ///
    /// See also: [`with_field_writer`][Self::with_field_writer].
    pub fn with_field_writers(
        mut self,
        writers: impl IntoIterator<Item = (FieldPath, Arc<dyn LayoutStrategy>)>,
    ) -> Self {
        for (field_path, strategy) in writers {
            self.leaf_writers
                .insert(self.validate_path(field_path), strategy);
        }
        self
    }

    /// Selects shredding schemas for the Variant columns handled by this dispatcher.
    pub fn with_variant_shredding(mut self, policy: Arc<dyn VariantShreddingPolicy>) -> Self {
        self.variant_shredding = Some(policy);
        self
    }

    /// Override the default strategy for leaf columns that don't have overrides.
    pub fn with_default_strategy(mut self, default: Arc<dyn LayoutStrategy>) -> Self {
        self.leaf = default;
        self
    }

    /// Override the strategy for compressing struct validity at all levels of the schema tree.
    pub fn with_validity_strategy(mut self, validity: Arc<dyn LayoutStrategy>) -> Self {
        self.validity = validity;
        self
    }

    /// Add a dtype-dispatch rule checked ahead of previously registered rules and the defaults.
    pub fn with_dispatcher(mut self, dispatcher: impl TableDispatch + 'static) -> Self {
        self.dispatchers.insert(0, Arc::new(dispatcher));
        self
    }

    /// Replace the ordered dtype-dispatch rules. Streams matched by no rule still fall back to
    /// the leaf strategy.
    pub fn with_dispatchers(
        mut self,
        dispatchers: impl IntoIterator<Item = Arc<dyn TableDispatch>>,
    ) -> Self {
        self.dispatchers = dispatchers.into_iter().collect();
        self
    }

    /// Returns the fallback leaf strategy.
    pub fn leaf_strategy(&self) -> &Arc<dyn LayoutStrategy> {
        &self.leaf
    }

    /// Returns the struct validity strategy.
    pub fn validity_strategy(&self) -> &Arc<dyn LayoutStrategy> {
        &self.validity
    }

    /// Returns a clean child dispatcher (without field-path overrides) for nested columns.
    pub fn child_dispatcher(&self) -> Self {
        self.descend_clean()
    }

    /// Enable writing list fields with [`ListLayoutStrategy`].
    ///
    /// **Note**: this is an unstable and experimental layout that is expected to change.
    /// Using it may lead to unreadable files in the future.
    pub fn with_list_layout(self) -> Self {
        self.with_list_layout_factory(|strategy| Arc::new(strategy))
    }

    /// Enable writing list fields with [`ListLayoutStrategy`] and wrap each list writer. This
    /// allows repartitioning or zoning to operate in the list's outer-row space before shredding.
    ///
    /// **Note**: this is an unstable and experimental layout that is expected to change.
    /// Using it may lead to unreadable files in the future.
    pub fn with_list_layout_factory(
        self,
        factory: impl Fn(ListLayoutStrategy) -> Arc<dyn LayoutStrategy> + Send + Sync + 'static,
    ) -> Self {
        self.with_dispatcher(ListDispatch(Arc::new(factory)))
    }

    /// Enable writing the given extension types with the experimental extension layout.
    ///
    /// Opted-in types with struct storage use the struct writer when the write context allows the
    /// layout, and a field override below such an extension applies to its storage field. Any
    /// other extension column goes to the leaf writer, so overrides below it have no effect.
    pub fn with_extension_layout(self, ids: impl IntoIterator<Item = ExtId>) -> Self {
        let ids: HashSet<ExtId> = ids.into_iter().collect();
        if ids.is_empty() {
            return self;
        }

        self.with_dispatcher(ExtensionDispatch(ids))
    }
}

impl TableStrategy {
    /// Build the [`StructStrategy`] used to write a struct-typed stream at this level.
    ///
    /// Each field that has an override (or a deeper override beneath it) is resolved up front;
    /// every other field falls through to a clean descended dispatcher.
    fn struct_strategy(&self) -> StructStrategy {
        let mut field_writers: HashMap<FieldName, Arc<dyn LayoutStrategy>> = HashMap::default();

        // The distinct named first-segments of our override paths are the only fields that need
        // anything other than the default dispatcher.
        let mut named_first: HashSet<FieldName> = HashSet::default();
        for path in self.leaf_writers.keys() {
            if let Some(Field::Name(name)) = path.parts().first() {
                named_first.insert(name.clone());
            }
        }

        for name in named_first {
            // `validate_path` forbids overlapping overrides, so a name has *either* an exact
            // single-segment override *or* deeper overrides, never both.
            let writer = match self.leaf_writers.get(&FieldPath::from_name(name.clone())) {
                Some(exact) => Arc::clone(exact),
                None => {
                    Arc::new(self.descend(&Field::Name(name.clone()))) as Arc<dyn LayoutStrategy>
                }
            };
            field_writers.insert(name, writer);
        }

        StructStrategy::new(Arc::clone(&self.validity), Arc::new(self.descend_clean()))
            .with_field_writers(field_writers)
    }

    /// Descend into a subfield, retaining only the overrides that apply beneath it (rebased to be
    /// relative to the child).
    fn descend(&self, field: &Field) -> Self {
        let mut new_writers = HashMap::with_capacity(self.leaf_writers.len());

        for (field_path, strategy) in &self.leaf_writers {
            if field_path.parts().first() == Some(field)
                && let Some(subpath) = field_path.clone().step_into()
                && !subpath.is_root()
            {
                new_writers.insert(subpath, Arc::clone(strategy));
            }
        }

        Self {
            leaf_writers: new_writers,
            ..self.descend_clean()
        }
    }

    /// A copy of this dispatcher with no overrides, used as the default child strategy for fields
    /// that carry no override.
    fn descend_clean(&self) -> Self {
        Self {
            variant_shredding: self.variant_shredding.clone(),
            leaf_writers: HashMap::default(),
            validity: Arc::clone(&self.validity),
            leaf: Arc::clone(&self.leaf),
            dispatchers: self.dispatchers.clone(),
        }
    }

    fn validate_path(&self, path: FieldPath) -> FieldPath {
        assert!(
            !path.is_root(),
            "Do not set override as a root strategy, instead set the default strategy"
        );

        // Validate that the field path does not conflict with any overrides
        // that we've added by overlapping.
        for field_path in self.leaf_writers.keys() {
            assert!(
                !path.overlap(field_path),
                "Override for field_path {path} conflicts with existing override for {field_path}"
            );
        }

        path
    }
}

/// Dispatches each stream to the first matching [`TableDispatch`] rule, or to the leaf strategy.
#[async_trait]
impl LayoutStrategy for TableStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype();
        let strategy = self
            .dispatchers
            .iter()
            .find_map(|rule| rule.dispatch(dtype, self))
            .unwrap_or_else(|| Arc::clone(&self.leaf));
        strategy
            .write_stream(ctx, segment_sink, stream, eof, session)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::task::Poll;

    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::field_path;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_io::session::RuntimeSessionExt;

    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layouts::chunked::Chunked;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::collect::CollectStrategy;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::list::List;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::SESSION;
    use crate::test::new_session;

    async fn write<S: LayoutStrategy>(strategy: &S, array: ArrayRef) -> VortexResult<LayoutRef> {
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        let session = new_session().with_tokio();
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments,
                stream,
                eof,
                &session,
            )
            .await
    }

    // Segment allocation follows task scheduling; normalize IDs while preserving aliases.
    fn display_tree_with_canonical_segments(layout: &LayoutRef) -> String {
        let tree = layout.display_tree().to_string();
        let mut segments = Vec::new();
        tree.lines()
            .map(|line| {
                let Some((prefix, segment)) = line.rsplit_once("segment: ") else {
                    return line.to_owned();
                };
                let index = segments
                    .iter()
                    .position(|id| *id == segment)
                    .unwrap_or_else(|| {
                        let index = segments.len();
                        segments.push(segment);
                        index
                    });
                format!("{prefix}segment: {index}")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A plain table dispatcher with no overrides. `flat` here is both the validity and leaf
    /// strategy.
    fn flat_table() -> TableStrategy {
        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        TableStrategy::new(Arc::clone(&flat), flat)
    }

    /// The dispatcher shreds a top-level struct into one child per field.
    #[tokio::test]
    async fn dispatches_struct() -> VortexResult<()> {
        let struct_array = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2, 3].into_array()),
                ("b", buffer![10i32, 20, 30].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();

        let layout = write(&flat_table(), struct_array).await?;
        insta::assert_snapshot!(layout.display_tree(), @r"
        vortex.struct, dtype: {a=i32, b=i32}, children: 2
        ├── a: vortex.flat, dtype: i32, segment: 0
        └── b: vortex.flat, dtype: i32, segment: 1
        ");
        Ok(())
    }

    /// A `list<list<i32>>` column: the dispatcher recurses into itself so the outer list's
    /// `elements` are decomposed as a nested `ListLayout`.
    #[tokio::test]
    async fn dispatches_nested_list() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner = ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5, 6].into_array(),
            buffer![0u32, 2, 5, 5, 6].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let outer = ListArray::try_new(
            inner,
            buffer![0u32, 2, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let layout = write(&flat_table().with_list_layout(), outer).await?;
        insta::assert_snapshot!(layout.display_tree(), @r"
        vortex.list, dtype: list(list(i32)), children: 2
        ├── elements: vortex.list, dtype: list(i32), children: 2
        │   ├── elements: vortex.flat, dtype: i32, segment: 1
        │   └── offsets: vortex.flat, dtype: u64, segment: 2
        └── offsets: vortex.flat, dtype: u64, segment: 0
        ");
        Ok(())
    }

    /// A `struct<{ items: list<struct<{a,b}>>? }>` column: list decomposition recurses into struct
    /// decomposition for the elements, and a nullable list writes a validity child.
    #[tokio::test]
    async fn dispatches_struct_list_struct() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner_struct = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2, 3, 4, 5].into_array()),
                ("b", buffer![10i32, 20, 30, 40, 50].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();
        let items = ListArray::try_new(
            inner_struct,
            buffer![0u32, 2, 5, 5].into_array(),
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
            &mut ctx,
        )?
        .into_array();
        let st = StructArray::from_fields([("items", items)].as_slice())?.into_array();

        let layout = write(&flat_table().with_list_layout(), st).await?;
        insta::assert_snapshot!(layout.display_tree(), @r"
        vortex.struct, dtype: {items=list({a=i32, b=i32})?}, children: 1
        └── items: vortex.list, dtype: list({a=i32, b=i32})?, children: 3
            ├── elements: vortex.struct, dtype: {a=i32, b=i32}, children: 2
            │   ├── a: vortex.flat, dtype: i32, segment: 2
            │   └── b: vortex.flat, dtype: i32, segment: 3
            ├── offsets: vortex.flat, dtype: u64, segment: 0
            └── validity: vortex.flat, dtype: bool, segment: 1
        ");
        Ok(())
    }

    /// A multi-chunk `list<i32>` written with a chunked leaf: each sub-column (`elements`,
    /// `offsets`) becomes its own `ChunkedLayout`, so elements are chunked independently of rows.
    /// This is the "list-of-chunkeds" topology top-level decomposition unlocks.
    #[tokio::test]
    async fn dispatches_chunked_list() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunk0 = ListArray::try_new(
            buffer![1i32, 2, 3].into_array(),
            buffer![0u32, 2, 3].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let chunk1 = ListArray::try_new(
            buffer![4i32, 5, 6, 7].into_array(),
            buffer![0u32, 1, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let dtype = chunk0.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk0, chunk1], dtype)?.into_array();

        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let dispatcher = TableStrategy::new(
            Arc::clone(&flat),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        )
        .with_list_layout();
        let layout = write(&dispatcher, chunked).await?;
        insta::assert_snapshot!(display_tree_with_canonical_segments(&layout), @r"
        vortex.list, dtype: list(i32), children: 2
        ├── elements: vortex.chunked, dtype: i32, children: 2
        │   ├── [0]: vortex.flat, dtype: i32, segment: 0
        │   └── [1]: vortex.flat, dtype: i32, segment: 1
        └── offsets: vortex.chunked, dtype: u64, children: 2
            ├── [0]: vortex.flat, dtype: u64, segment: 2
            └── [1]: vortex.flat, dtype: u64, segment: 3
        ");
        Ok(())
    }

    /// List validity is chunked by the leaf strategy, not collected into one array by the struct
    /// validity strategy: a nested list's validity has a row per element of its parent, so one
    /// array of it can be as large as the parent's elements.
    #[tokio::test]
    async fn chunks_nested_list_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut chunks = Vec::new();
        for _ in 0..2 {
            let inner = ListArray::try_new(
                buffer![1i32, 2, 3].into_array(),
                buffer![0u32, 2, 2, 3].into_array(),
                Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
                &mut ctx,
            )?
            .into_array();
            chunks.push(
                ListArray::try_new(
                    inner,
                    buffer![0u32, 1, 3].into_array(),
                    Validity::NonNullable,
                    &mut ctx,
                )?
                .into_array(),
            );
        }
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let dispatcher = TableStrategy::new(
            Arc::new(CollectStrategy::new(FlatLayoutStrategy::default())),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        )
        .with_list_layout();
        let layout = write(&dispatcher, chunked).await?;
        insta::assert_snapshot!(display_tree_with_canonical_segments(&layout), @r"
        vortex.list, dtype: list(list(i32)?), children: 2
        ├── elements: vortex.list, dtype: list(i32)?, children: 3
        │   ├── elements: vortex.chunked, dtype: i32, children: 2
        │   │   ├── [0]: vortex.flat, dtype: i32, segment: 0
        │   │   └── [1]: vortex.flat, dtype: i32, segment: 1
        │   ├── offsets: vortex.chunked, dtype: u64, children: 2
        │   │   ├── [0]: vortex.flat, dtype: u64, segment: 2
        │   │   └── [1]: vortex.flat, dtype: u64, segment: 3
        │   └── validity: vortex.chunked, dtype: bool, children: 2
        │       ├── [0]: vortex.flat, dtype: bool, segment: 4
        │       └── [1]: vortex.flat, dtype: bool, segment: 5
        └── offsets: vortex.chunked, dtype: u64, children: 2
            ├── [0]: vortex.flat, dtype: u64, segment: 6
            └── [1]: vortex.flat, dtype: u64, segment: 7
        ");
        Ok(())
    }

    /// A wrapper can repartition and zone lists in outer-row space before decomposition.
    #[tokio::test]
    async fn wraps_list_strategy_before_decomposition() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let list = ListArray::try_new(
            PrimitiveArray::from_iter(0..9_i32).into_array(),
            PrimitiveArray::from_iter(0..=9_u32).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let row_block_size = NonZeroUsize::new(4).vortex_expect("4 is non-zero");
        let zone_len = NonZeroU32::new(4).vortex_expect("4 is non-zero");
        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let stats = Arc::clone(&flat);
        let chunked: Arc<dyn LayoutStrategy> =
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
        let dispatcher = TableStrategy::new(Arc::clone(&flat), chunked).with_list_layout_factory(
            move |list_layout| {
                let zoned = ZonedStrategy::new(
                    list_layout,
                    Arc::clone(&stats),
                    ZonedLayoutOptions::with_one_default_zone(zone_len),
                );
                Arc::new(RepartitionStrategy::new(
                    zoned,
                    RepartitionWriterOptions {
                        block_size_minimum: 0,
                        block_len_multiple: row_block_size.get(),
                        block_size_target: None,
                        canonicalize: false,
                    },
                )) as Arc<dyn LayoutStrategy>
            },
        );

        let layout = write(&dispatcher, list).await?;
        assert_eq!(layout.as_::<Zoned>().zone_maps()[0].zone_len(), 4);
        assert_eq!(layout.as_::<Zoned>().child_row_count(1), 3);

        let data = layout
            .slot(0)?
            .vortex_expect("ZonedLayout always has a data child");
        assert!(data.is::<List>());
        assert_eq!(data.row_count(), 9);
        Ok(())
    }

    /// A non-struct stream is not shredded; it is handed straight to the leaf strategy.
    #[tokio::test]
    async fn non_struct_input_uses_leaf() -> VortexResult<()> {
        let primitive = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let layout = write(&flat_table(), primitive).await?;
        insta::assert_snapshot!(layout.display_tree(), @"vortex.flat, dtype: i32, segment: 0");
        Ok(())
    }

    #[tokio::test]
    async fn unshredded_variant_chunks_share_a_row_block() -> VortexResult<()> {
        let batch = ConstantArray::new(Scalar::variant(Scalar::from(42i32)), 2).into_array();
        let input = ChunkedArray::try_new(vec![batch.clone(); 4], batch.dtype().clone())?;
        let strategy = flat_table().with_default_strategy(Arc::new(RepartitionStrategy::new(
            FlatLayoutStrategy::default(),
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 8,
                block_size_target: None,
                canonicalize: false,
            },
        )));
        let layout = write(&strategy, input.into_array()).await?;
        assert!(layout.is::<Flat>());
        assert_eq!(layout.row_count(), 8);
        Ok(())
    }

    /// A multi-chunk struct is transposed per field; each column is written by a chunked leaf.
    #[tokio::test]
    async fn chunked_struct() -> VortexResult<()> {
        let validity: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let chunked_flat: Arc<dyn LayoutStrategy> =
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()));
        let dispatcher = TableStrategy::new(validity, chunked_flat);

        let c0 = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2].into_array()),
                ("b", buffer![10i32, 20].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();
        let c1 = StructArray::from_fields(
            [
                ("a", buffer![3i32].into_array()),
                ("b", buffer![30i32].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();
        let dtype = c0.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![c0, c1], dtype)?.into_array();

        let layout = write(&dispatcher, chunked).await?;
        insta::assert_snapshot!(display_tree_with_canonical_segments(&layout), @r"
        vortex.struct, dtype: {a=i32, b=i32}, children: 2
        ├── a: vortex.chunked, dtype: i32, children: 2
        │   ├── [0]: vortex.flat, dtype: i32, segment: 0
        │   └── [1]: vortex.flat, dtype: i32, segment: 1
        └── b: vortex.chunked, dtype: i32, children: 2
            ├── [0]: vortex.flat, dtype: i32, segment: 2
            └── [1]: vortex.flat, dtype: i32, segment: 3
        ");
        Ok(())
    }

    /// A field override on a struct field is honored ahead of the default leaf strategy.
    #[tokio::test]
    async fn field_override_is_used() -> VortexResult<()> {
        let struct_array = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2, 3].into_array()),
                ("b", buffer![10i32, 20, 30].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();

        let strategy = flat_table().with_field_writer(
            field_path!(a),
            Arc::new(RepartitionStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                RepartitionWriterOptions {
                    block_size_minimum: 0,
                    block_len_multiple: 2,
                    block_size_target: None,
                    canonicalize: false,
                },
            )),
        );
        let layout = write(&strategy, struct_array).await?;
        assert_eq!(layout.nchildren(), 2);
        let overridden = layout.slot(1)?.vortex_expect("field a");
        assert!(overridden.is::<Chunked>());
        assert_eq!(overridden.nchildren(), 2);
        assert_eq!(
            overridden.slot(0)?.vortex_expect("first chunk").row_count(),
            2
        );
        assert_eq!(
            overridden
                .slot(1)?
                .vortex_expect("second chunk")
                .row_count(),
            1
        );
        assert!(layout.slot(2)?.vortex_expect("field b").is::<Flat>());
        Ok(())
    }

    #[test]
    #[should_panic(
        expected = "Override for field_path $a.$b conflicts with existing override for $a.$b.$c"
    )]
    fn test_overlapping_paths_fail() {
        let flat = Arc::new(FlatLayoutStrategy::default());

        // Success
        let path = TableStrategy::new(
            Arc::<FlatLayoutStrategy>::clone(&flat),
            Arc::<FlatLayoutStrategy>::clone(&flat),
        )
        .with_field_writer(field_path!(a.b.c), Arc::<FlatLayoutStrategy>::clone(&flat));

        // Should panic right here.
        let _path = path.with_field_writer(field_path!(a.b), flat);
    }

    #[test]
    #[should_panic(
        expected = "Do not set override as a root strategy, instead set the default strategy"
    )]
    fn test_root_override() {
        let flat = Arc::new(FlatLayoutStrategy::default());
        let _strategy = TableStrategy::new(
            Arc::<FlatLayoutStrategy>::clone(&flat),
            Arc::<FlatLayoutStrategy>::clone(&flat),
        )
        .with_field_writer(FieldPath::root(), flat);
    }

    #[tokio::test]
    #[should_panic(expected = "panic while transposing table stream")]
    async fn table_fanout_panic_propagates() {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (_, eof) = SequenceId::root().split();
        let dtype = DType::Struct(
            StructFields::from_iter([(
                "a",
                DType::Primitive(PType::I32, Nullability::NonNullable),
            )]),
            Nullability::NonNullable,
        );
        let stream = futures::stream::poll_fn(|_| -> Poll<Option<VortexResult<SequentialChunk>>> {
            panic!("panic while transposing table stream");
        });
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(FlatLayoutStrategy::default()),
        );

        strategy
            .write_stream(
                ctx.into(),
                segments,
                SequentialStreamAdapter::new(dtype, stream).sendable(),
                eof,
                &SESSION,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn custom_dispatcher_runs_ahead_of_defaults_and_falls_back() -> VortexResult<()> {
        let struct_array = StructArray::from_fields(
            [
                ("a", buffer![1i32, 2, 3].into_array()),
                ("b", buffer![10i64, 20, 30].into_array()),
            ]
            .as_slice(),
        )?
        .into_array();

        let chunked_i32 = Arc::new(RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 2,
                block_size_target: None,
                canonicalize: false,
            },
        ));
        let strategy =
            flat_table().with_dispatcher(move |dtype: &DType, _table: &TableStrategy| {
                matches!(dtype, DType::Primitive(PType::I32, _))
                    .then(|| Arc::clone(&chunked_i32) as Arc<dyn LayoutStrategy>)
            });
        let layout = write(&strategy, struct_array.clone()).await?;
        assert!(layout.slot(1)?.vortex_expect("field a").is::<Chunked>());
        assert!(layout.slot(2)?.vortex_expect("field b").is::<Flat>());

        // Clearing dispatchers sends even structs straight to the leaf strategy.
        let leaf_only = flat_table().with_dispatchers([]);
        let flat_struct = write(&leaf_only, struct_array).await?;
        assert!(flat_struct.is::<Flat>());
        Ok(())
    }
}
