// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::iter;
use std::sync::Arc;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::Follow;
use flatbuffers::WIPOffset;
use flatbuffers::root;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayContext;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::ArraySlots;
use crate::ExecutionCtx;
use crate::VortexSessionExecute;
use crate::array::ArrayDeserialization;
use crate::array::ArrayId;
use crate::array::ArrayPluginRef;
use crate::array::new_foreign_array;
use crate::arrays::write_parent_reductions;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::dtype::TryFromBytes;
use crate::flatbuffers::FlatBuffer;
use crate::flatbuffers::WriteFlatBuffer;
use crate::flatbuffers::array as fba;
use crate::flatbuffers::array::Compression;
use crate::optimizer::mark_decoded_optimized;
use crate::session::ArraySessionExt;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsSet;

/// Options for serializing an array.
#[derive(Default, Debug)]
pub struct SerializeOptions {
    /// The starting position within an external stream or file. This offset is used to compute
    /// appropriate padding to enable zero-copy reads.
    pub offset: usize,
    /// Whether to include sufficient zero-copy padding.
    pub include_padding: bool,
}

impl ArrayRef {
    /// Serialize the array into a sequence of byte buffers that should be written contiguously.
    /// This function returns a vec to avoid copying data buffers.
    ///
    /// Optionally, padding can be included to guarantee buffer alignment and ensure zero-copy
    /// reads within the context of an external file or stream. In this case, the alignment of
    /// the first byte buffer should be respected when writing the buffers to the stream or file.
    ///
    /// The format of this blob is a sequence of data buffers, possible with prefixed padding,
    /// followed by a flatbuffer containing an [`fba::Array`] message, and ending with a
    /// little-endian u32 describing the length of the flatbuffer message.
    pub fn serialize(
        &self,
        ctx: &ArrayContext,
        session: &VortexSession,
        options: &SerializeOptions,
    ) -> VortexResult<Vec<ByteBuffer>> {
        // Resolve the wire representation once. Serializers may choose historical IDs and may
        // provide downgraded buffers or children that differ from the in-memory array tree.
        let root = ArrayNodeFlatBuffer::try_new(ctx, session, self)?;
        serialize_flatbuffer(root, options)
    }

    /// Serialize the array in a single pass, falling back to write-time rewrites or single-step
    /// execution when `ctx` rejects a wire ID.
    ///
    /// Each node is probed with [`ArrayPlugin::serialized_id`] before calling
    /// [`ArrayPlugin::serialize`]. Permitted nodes serialize once and keep their results even if a
    /// descendant falls back; only disallowed non-canonical nodes are rewritten or executed.
    ///
    /// # Errors
    ///
    /// Returns an error if a canonical array produces a disallowed or unsupported wire ID, if
    /// normalization exceeds the execution iteration limit, or if serialization or execution fails.
    ///
    /// [`ArrayPlugin::serialized_id`]: crate::ArrayPlugin::serialized_id
    /// [`ArrayPlugin::serialize`]: crate::ArrayPlugin::serialize
    pub fn serialize_with_fallback(
        &self,
        ctx: &ArrayContext,
        session: &VortexSession,
        options: &SerializeOptions,
    ) -> VortexResult<Vec<ByteBuffer>> {
        let root = ArrayNodeFlatBuffer::try_new_with_fallback(ctx, session, self)?;
        serialize_flatbuffer(root, options)
    }
}

fn serialize_flatbuffer(
    root: ArrayNodeFlatBuffer<'_>,
    options: &SerializeOptions,
) -> VortexResult<Vec<ByteBuffer>> {
    let array_buffers = root.array.buffers();

    // Allocate result buffers, including a possible padding buffer for each.
    let mut buffers = vec![];
    let mut fb_buffers = Vec::with_capacity(buffers.capacity());

    // If we're including padding, we need to find the maximum required buffer alignment.
    let max_alignment = array_buffers
        .iter()
        .map(|buf| buf.alignment())
        .chain(iter::once(FlatBuffer::alignment()))
        .max()
        .unwrap_or_else(FlatBuffer::alignment);

    // Create a shared buffer of zeros we can use for padding
    let zeros = ByteBuffer::zeroed(max_alignment.as_usize());

    // We push an empty buffer with the maximum alignment, so then subsequent buffers
    // will be aligned. For subsequent buffers, we always push a 1-byte alignment.
    buffers.push(ByteBuffer::zeroed_aligned(0, max_alignment));

    // Keep track of where we are in the "file" to calculate padding.
    let mut pos = options.offset;

    // Push all the array buffers with padding as necessary.
    for buffer in array_buffers {
        let padding = if options.include_padding {
            let padding = pos.next_multiple_of(buffer.alignment().as_usize()) - pos;
            if padding > 0 {
                pos += padding;
                buffers.push(zeros.slice(0..padding));
            }
            padding
        } else {
            0
        };

        fb_buffers.push(fba::Buffer::new(
            u16::try_from(padding).vortex_expect("padding fits into u16"),
            buffer.alignment().exponent(),
            Compression::None,
            u32::try_from(buffer.len())
                .map_err(|_| vortex_err!("All buffers must fit into u32 for serialization"))?,
        ));

        pos += buffer.len();
        buffers.push(buffer.aligned(Alignment::none()));
    }

    // Set up the flatbuffer builder
    let mut fbb = FlatBufferBuilder::new();

    let fb_root = root.try_write_flatbuffer(&mut fbb)?;

    let fb_buffers = fbb.create_vector(&fb_buffers);
    let fb_array = fba::Array::create(
        &mut fbb,
        &fba::ArrayArgs {
            root: Some(fb_root),
            buffers: Some(fb_buffers),
        },
    );
    fbb.finish_minimal(fb_array);
    let (fb_vec, fb_start) = fbb.collapse();
    let fb_end = fb_vec.len();
    let fb_buffer = ByteBuffer::from(fb_vec).slice(fb_start..fb_end);
    let fb_length = fb_buffer.len();

    if options.include_padding {
        let padding = pos.next_multiple_of(FlatBuffer::alignment().as_usize()) - pos;
        if padding > 0 {
            buffers.push(zeros.slice(0..padding));
        }
    }
    buffers.push(fb_buffer);

    // Finally, we write down the u32 length for the flatbuffer.
    buffers.push(ByteBuffer::from(
        u32::try_from(fb_length)
            .map_err(|_| vortex_err!("Array metadata flatbuffer must fit into u32 for serialization. Array encoding tree is too large."))?
            .to_le_bytes()
            .to_vec(),
    ));

    Ok(buffers)
}

/// Outcome of building a node in [`ArraySerializationTree::try_new_with_fallback`].
///
/// Separating wire rejections from [`VortexError`] lets rewrite probing reject a candidate subtree
/// without allocating errors or swallowing real serializer and execution failures.
enum FallbackTree {
    Built(ArraySerializationTree),
    Rejected(FallbackRejection),
}

enum FallbackRejection {
    DisallowedId(ArrayId),
    Unsupported(ArrayId),
}

impl FallbackRejection {
    fn into_error(self) -> VortexError {
        match self {
            Self::DisallowedId(id) => {
                vortex_err!("Serialized array ID {id} not permitted by ctx")
            }
            Self::Unsupported(id) => {
                vortex_err!("Array {id} does not support serialization")
            }
        }
    }
}

impl FallbackTree {
    fn reject_canonical(probed: Option<ArrayId>, array: &ArrayRef) -> Self {
        match probed {
            Some(id) => Self::Rejected(FallbackRejection::DisallowedId(id)),
            None => Self::Rejected(FallbackRejection::Unsupported(array.encoding_id())),
        }
    }
}

#[derive(Clone, Debug)]
struct ArraySerializationTree {
    source: ArrayRef,
    serialized_id: ArrayId,
    metadata: Vec<u8>,
    buffers: Vec<ByteBuffer>,
    children: Vec<ArraySerializationTree>,
}

impl ArraySerializationTree {
    fn try_new(
        ctx: &ArrayContext,
        session: &VortexSession,
        source: &ArrayRef,
    ) -> VortexResult<Self> {
        let Some(serialized_id) = session.array_serialized_id(source)? else {
            vortex_bail!(
                "Array {} does not support serialization",
                source.encoding_id()
            );
        };

        // Check edition permissions before calling `serialize` (which may compact or copy buffers)
        // and before flatbuffer encoding interns any ancestor or sibling IDs into `ctx`.
        if !ctx.permits(&serialized_id) {
            vortex_bail!("Serialized array ID {serialized_id} not permitted by ctx");
        }

        let serialization = serialize_checked(source, serialized_id, session)?;

        let children = serialization
            .children
            .iter()
            .map(|child| Self::try_new(ctx, session, child))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(Self {
            source: source.clone(),
            serialized_id: serialization.serialized_id,
            metadata: serialization.metadata,
            buffers: serialization.buffers,
            children,
        })
    }

    /// Build a serialization tree in a single pass, rewriting or executing disallowed nodes.
    ///
    /// Each node is probed before calling its serializer. Permitted nodes serialize once and
    /// normalize their wire children recursively without allocating an [`ExecutionCtx`].
    /// Disallowed non-canonical nodes first try [`write_parent_reductions`] and otherwise lazily
    /// initialize `exec_ctx` and execute one step at a time up to `exec_ctx.max_iterations()`.
    fn try_new_with_fallback(
        ctx: &ArrayContext,
        session: &VortexSession,
        source: &ArrayRef,
        exec_ctx: &mut Option<ExecutionCtx>,
    ) -> VortexResult<FallbackTree> {
        // Fast path: probe and serialize without cloning `source` or creating an `ExecutionCtx`.
        let probed = session
            .arrays()
            .serialized_id_if_registered(source, session)?;

        if let Some(serialized_id) = probed
            && ctx.permits(&serialized_id)
        {
            return Self::serialize_with_fallback_children(
                ctx,
                session,
                source,
                serialized_id,
                exec_ctx,
            );
        }

        if source.is_canonical() {
            return Ok(FallbackTree::reject_canonical(probed, source));
        }

        if probed.is_some()
            && let Some(tree) = try_rewrite_and_build(source, ctx, session, exec_ctx)?
        {
            return Ok(FallbackTree::Built(tree));
        }

        let mut array = source.clone();
        let max_iterations = exec_ctx
            .get_or_insert_with(|| session.create_execution_ctx())
            .max_iterations();

        for _ in 0..max_iterations {
            let ctx_ref = exec_ctx.get_or_insert_with(|| session.create_execution_ctx());
            let next = array.clone().execute::<ArrayRef>(ctx_ref)?;
            next.statistics().inherit_from(array.statistics());
            array = next;

            let probed = session
                .arrays()
                .serialized_id_if_registered(&array, session)?;

            match probed {
                Some(serialized_id) if ctx.permits(&serialized_id) => {
                    return Self::serialize_with_fallback_children(
                        ctx,
                        session,
                        &array,
                        serialized_id,
                        exec_ctx,
                    );
                }
                id if array.is_canonical() => {
                    return Ok(FallbackTree::reject_canonical(id, &array));
                }
                Some(_) => {
                    if let Some(tree) = try_rewrite_and_build(&array, ctx, session, exec_ctx)? {
                        return Ok(FallbackTree::Built(tree));
                    }
                }
                None => {}
            }
        }

        vortex_bail!(
            "Exceeded maximum iterations ({max_iterations}) while normalizing {} for serialization",
            array.encoding_id()
        )
    }

    fn serialize_with_fallback_children(
        ctx: &ArrayContext,
        session: &VortexSession,
        source: &ArrayRef,
        serialized_id: ArrayId,
        exec_ctx: &mut Option<ExecutionCtx>,
    ) -> VortexResult<FallbackTree> {
        let serialization = serialize_checked(source, serialized_id, session)?;
        let mut children = Vec::with_capacity(serialization.children.len());

        for child in &serialization.children {
            match Self::try_new_with_fallback(ctx, session, child, exec_ctx)? {
                FallbackTree::Built(tree) => children.push(tree),
                rejected @ FallbackTree::Rejected(_) => return Ok(rejected),
            }
        }

        Ok(FallbackTree::Built(Self {
            source: source.clone(),
            serialized_id: serialization.serialized_id,
            metadata: serialization.metadata,
            buffers: serialization.buffers,
            children,
        }))
    }

    fn nbuffers_recursive(&self) -> usize {
        self.buffers.len()
            + self
                .children
                .iter()
                .map(Self::nbuffers_recursive)
                .sum::<usize>()
    }

    fn buffers(&self) -> Vec<ByteBuffer> {
        let mut buffers = Vec::with_capacity(self.nbuffers_recursive());
        self.append_buffers(&mut buffers);
        buffers
    }

    fn append_buffers(&self, buffers: &mut Vec<ByteBuffer>) {
        buffers.extend(self.buffers.iter().cloned());
        for child in &self.children {
            child.append_buffers(buffers);
        }
    }
}

/// Serialize `array` and verify that the serializer emitted the wire ID reported by its probe.
fn serialize_checked(
    array: &ArrayRef,
    expected_id: ArrayId,
    session: &VortexSession,
) -> VortexResult<ArraySerialization> {
    let Some(serialization) = session.array_serialize(array)? else {
        vortex_bail!(
            "Array {} does not support serialization",
            array.encoding_id()
        );
    };

    vortex_ensure_eq!(
        serialization.serialized_id,
        expected_id,
        "array serializer {} wire ID mismatch between serialized_id and serialize",
        array.encoding_id(),
    );

    Ok(serialization)
}

/// Try [`write_parent_reductions`] on each slot of a disallowed wrapper, accepting the first
/// rewrite whose root wire ID is directly permitted and whose subtree builds without rejection.
fn try_rewrite_and_build(
    array: &ArrayRef,
    ctx: &ArrayContext,
    session: &VortexSession,
    exec_ctx: &mut Option<ExecutionCtx>,
) -> VortexResult<Option<ArraySerializationTree>> {
    let reductions = write_parent_reductions();

    for (child_idx, slot) in array.slots().iter().enumerate() {
        let Some(child) = slot else {
            continue;
        };

        let Some(rewritten) = reductions.reduce_parent(child, array, child_idx)? else {
            continue;
        };

        // Only accept a rewrite whose root wire ID is directly permitted; otherwise fall back to
        // executing the original array.
        let Some(rewritten_id) = session
            .arrays()
            .serialized_id_if_registered(&rewritten, session)?
        else {
            continue;
        };

        if !ctx.permits(&rewritten_id) {
            continue;
        }

        rewritten.statistics().inherit_from(array.statistics());

        match ArraySerializationTree::try_new_with_fallback(ctx, session, &rewritten, exec_ctx)? {
            FallbackTree::Built(tree) => return Ok(Some(tree)),
            FallbackTree::Rejected(_) => continue,
        }
    }

    Ok(None)
}

/// A utility struct for creating an [`fba::ArrayNode`] flatbuffer.
pub struct ArrayNodeFlatBuffer<'a> {
    ctx: &'a ArrayContext,
    array: ArraySerializationTree,
}

impl<'a> ArrayNodeFlatBuffer<'a> {
    pub fn try_new(
        ctx: &'a ArrayContext,
        session: &'a VortexSession,
        array: &ArrayRef,
    ) -> VortexResult<Self> {
        let array = ArraySerializationTree::try_new(ctx, session, array)?;
        Self::from_tree(ctx, array)
    }

    fn try_new_with_fallback(
        ctx: &'a ArrayContext,
        session: &'a VortexSession,
        array: &ArrayRef,
    ) -> VortexResult<Self> {
        let mut exec_ctx = None;
        match ArraySerializationTree::try_new_with_fallback(ctx, session, array, &mut exec_ctx)? {
            FallbackTree::Built(tree) => Self::from_tree(ctx, tree),
            FallbackTree::Rejected(rejection) => Err(rejection.into_error()),
        }
    }

    fn from_tree(ctx: &'a ArrayContext, array: ArraySerializationTree) -> VortexResult<Self> {
        let n_buffers_recursive = array.nbuffers_recursive();
        if n_buffers_recursive > u16::MAX as usize {
            vortex_bail!(
                "Array and all descendent arrays can have at most u16::MAX buffers: {}",
                n_buffers_recursive
            );
        };
        Ok(Self { ctx, array })
    }

    pub fn try_write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<fba::ArrayNode<'fb>>> {
        self.try_write_node(fbb, &self.array, 0)
    }

    fn try_write_node<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
        array: &ArraySerializationTree,
        buffer_idx: u16,
    ) -> VortexResult<WIPOffset<fba::ArrayNode<'fb>>> {
        let encoding_idx = self.ctx.intern(&array.serialized_id).ok_or_else(|| {
            vortex_err!(
                "Serialized array ID {} not permitted by ctx",
                array.serialized_id
            )
        })?;

        let metadata =
            (!array.metadata.is_empty()).then(|| fbb.create_vector(array.metadata.as_slice()));

        // Assign buffer indices for all child arrays.
        let nbuffers = u16::try_from(array.buffers.len())
            .map_err(|_| vortex_err!("Array can have at most u16::MAX buffers"))?;
        let mut child_buffer_idx = buffer_idx + nbuffers;

        let children = array
            .children
            .iter()
            .map(|child| {
                // Update the number of buffers required.
                let msg = self.try_write_node(fbb, child, child_buffer_idx)?;

                child_buffer_idx = u16::try_from(child.nbuffers_recursive())
                    .ok()
                    .and_then(|nbuffers| nbuffers.checked_add(child_buffer_idx))
                    .ok_or_else(|| vortex_err!("Too many buffers (u16) for Array"))?;

                Ok(msg)
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let children = (!children.is_empty()).then(|| fbb.create_vector(&children));

        let buffers = (nbuffers > 0)
            .then(|| fbb.create_vector_from_iter((0..nbuffers).map(|i| i + buffer_idx)));
        let statistics = array.source.statistics();
        let stats = (!statistics.with_typed_stats_set(|stats| stats.values.is_empty()))
            .then(|| statistics.write_flatbuffer(fbb))
            .transpose()?;

        Ok(fba::ArrayNode::create(
            fbb,
            &fba::ArrayNodeArgs {
                encoding: encoding_idx,
                metadata,
                children,
                buffers,
                stats,
            },
        ))
    }
}

/// To minimize the serialized form, arrays do not persist their own dtype and length. Instead,
/// parent arrays pass this information down during deserialization.
pub trait ArrayChildren {
    /// Returns the nth child of the array with the given dtype and length.
    fn get(&self, index: usize, dtype: &DType, len: usize) -> VortexResult<ArrayRef>;

    /// The number of children.
    fn len(&self) -> usize;

    /// Returns true if there are no children.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T: AsRef<[ArrayRef]>> ArrayChildren for T {
    fn get(&self, index: usize, dtype: &DType, len: usize) -> VortexResult<ArrayRef> {
        let children = self.as_ref();
        let array = children.get(index).ok_or_else(|| {
            vortex_err!(
                "Array child index must be less than {}, got {index}",
                children.len()
            )
        })?;

        vortex_ensure_eq!(array.len(), len, "Array child {index} length mismatch");
        vortex_ensure_eq!(array.dtype(), dtype, "Array child {index} dtype mismatch");

        Ok(array.clone())
    }

    fn len(&self) -> usize {
        self.as_ref().len()
    }
}

/// [`SerializedArray`] represents a parsed but not-yet-decoded deserialized array.
/// It contains all the information from the serialized form, without anything extra. i.e.
/// it is missing a [`DType`] and `len`, and the `encoding_id` is not yet resolved to a concrete
/// vtable.
///
/// An [`SerializedArray`] can be fully decoded into an [`ArrayRef`] using the `decode` function.
#[derive(Clone)]
pub struct SerializedArray {
    // Typed as fb::ArrayNode
    flatbuffer: FlatBuffer,
    // The location of the current fb::ArrayNode
    flatbuffer_loc: usize,
    buffers: Arc<[BufferHandle]>,
}

impl Debug for SerializedArray {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SerializedArray")
            .field("encoding_id", &self.encoding_id())
            .field("children", &(0..self.nchildren()).map(|i| self.child(i)))
            .field(
                "buffers",
                &(0..self.nbuffers()).map(|i| self.buffer(i).ok()),
            )
            .field("metadata", &self.metadata())
            .finish()
    }
}

impl SerializedArray {
    /// Decode an [`SerializedArray`] into an [`ArrayRef`].
    pub fn decode(
        &self,
        dtype: &DType,
        len: usize,
        ctx: &ReadContext,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        // One snapshot per root lets every node borrow its plugin. A guard per node would exhaust
        // arc-swap's per-thread debt slots on deep trees and fall back to shared reference counts.
        session
            .arrays()
            .registry()
            .read(|plugins| self.view().decode(dtype, len, ctx, session, plugins))
    }

    /// Returns the array encoding.
    pub fn encoding_id(&self) -> u16 {
        self.view().encoding_id()
    }

    /// Returns the array metadata bytes.
    pub fn metadata(&self) -> &[u8] {
        self.view().metadata()
    }

    /// Returns the number of children.
    pub fn nchildren(&self) -> usize {
        self.view().nchildren()
    }

    /// Returns the nth child of the array.
    pub fn child(&self, idx: usize) -> SerializedArray {
        self.with_root(
            self.view()
                .child(idx)
                .vortex_expect("child index must be less than nchildren")
                .flatbuffer(),
        )
    }

    /// Returns the number of buffers.
    pub fn nbuffers(&self) -> usize {
        self.view().nbuffers()
    }

    /// Returns the nth buffer of the current array.
    pub fn buffer(&self, idx: usize) -> VortexResult<BufferHandle> {
        self.view().buffer(idx)
    }

    fn view(&self) -> SerializedArrayView<'_> {
        SerializedArrayView {
            flatbuffer: self.flatbuffer(),
            buffers: &self.buffers,
        }
    }
}

#[derive(Clone, Copy)]
struct SerializedArrayView<'a> {
    flatbuffer: fba::ArrayNode<'a>,
    buffers: &'a [BufferHandle],
}

impl<'a> SerializedArrayView<'a> {
    fn flatbuffer(&self) -> fba::ArrayNode<'a> {
        self.flatbuffer
    }

    fn decode(
        &self,
        dtype: &DType,
        len: usize,
        ctx: &ReadContext,
        session: &VortexSession,
        plugins: &HashMap<ArrayId, ArrayPluginRef>,
    ) -> VortexResult<ArrayRef> {
        let encoding_idx = self.flatbuffer().encoding();
        let encoding_id = ctx
            .resolve(encoding_idx)
            .ok_or_else(|| vortex_err!("Unknown encoding index: {}", encoding_idx))?;
        let Some(plugin) = plugins.get(&encoding_id) else {
            if session.allows_unknown() {
                return self.decode_foreign(encoding_id, dtype, len, ctx);
            }
            vortex_bail!("Unknown encoding: {}", encoding_id);
        };

        let children = SerializedArrayChildren {
            ser: *self,
            ctx,
            session,
            plugins,
        };

        let buffers = self.collect_buffers()?;

        let decoded = plugin.deserialize(
            ArrayDeserialization::new(
                encoding_id,
                dtype,
                len,
                self.metadata(),
                &buffers,
                &children,
            ),
            session,
        )?;

        assert_eq!(
            decoded.len(),
            len,
            "Array decoded from {} has incorrect length {}, expected {}",
            encoding_id,
            decoded.len(),
            len
        );
        assert_eq!(
            decoded.dtype(),
            dtype,
            "Array decoded from {} has incorrect dtype {}, expected {}",
            encoding_id,
            decoded.dtype(),
            dtype,
        );

        assert!(
            plugin.is_supported_encoding(&decoded.encoding_id()),
            "Array decoded from {} has incorrect encoding {}",
            encoding_id,
            decoded.encoding_id(),
        );

        // Populate statistics from the serialized array.
        if let Some(stats) = self.flatbuffer().stats() {
            let mut stats = StatsSet::from_flatbuffer(&stats, dtype, session)?;
            // Arrays with 0 or 1 elements are always (strict) sorted. Older writers could store
            // a sortedness hint that says otherwise, so the intrinsic fact takes precedence.
            if len <= 1 {
                stats.set(Stat::IsSorted, Precision::Exact(true.into()));
                stats.set(Stat::IsStrictSorted, Precision::Exact(true.into()));
            }
            decoded.statistics().set_all(stats);
        }

        mark_decoded_optimized(&decoded);
        Ok(decoded)
    }

    fn decode_foreign(
        &self,
        encoding_id: ArrayId,
        dtype: &DType,
        len: usize,
        ctx: &ReadContext,
    ) -> VortexResult<ArrayRef> {
        let children = (0..self.nchildren())
            .map(|idx| {
                let child = self.child(idx)?;
                let child_encoding_idx = child.flatbuffer().encoding();
                let child_encoding_id = ctx
                    .resolve(child_encoding_idx)
                    .ok_or_else(|| vortex_err!("Unknown encoding index: {}", child_encoding_idx))?;
                child
                    .decode_foreign(child_encoding_id, dtype, len, ctx)
                    .map(Some)
            })
            .collect::<VortexResult<ArraySlots>>()?;

        new_foreign_array(
            encoding_id,
            dtype.clone(),
            len,
            self.metadata().to_vec(),
            self.collect_buffers()?.into_owned(),
            children,
        )
    }

    fn encoding_id(&self) -> u16 {
        self.flatbuffer().encoding()
    }

    fn metadata(&self) -> &'a [u8] {
        self.flatbuffer()
            .metadata()
            .map(|metadata| metadata.bytes())
            .unwrap_or(&[])
    }

    fn nchildren(&self) -> usize {
        self.flatbuffer()
            .children()
            .map_or(0, |children| children.len())
    }

    fn child(&self, idx: usize) -> VortexResult<Self> {
        let Some(children) = self
            .flatbuffer()
            .children()
            .filter(|children| idx < children.len())
        else {
            vortex_bail!(
                "Invalid child index {idx} for array with {} children",
                self.nchildren()
            );
        };
        Ok(Self {
            flatbuffer: children.get(idx),
            buffers: self.buffers,
        })
    }

    fn nbuffers(&self) -> usize {
        self.flatbuffer()
            .buffers()
            .map_or(0, |buffers| buffers.len())
    }

    fn buffer(&self, idx: usize) -> VortexResult<BufferHandle> {
        let Some(fb_buffers) = self
            .flatbuffer()
            .buffers()
            .filter(|buffers| idx < buffers.len())
        else {
            vortex_bail!(
                "Invalid buffer index {idx} for array with {} buffers",
                self.nbuffers()
            );
        };
        self.resolve_buffer(fb_buffers.get(idx))
    }

    fn resolve_buffer(&self, buffer_idx: u16) -> VortexResult<BufferHandle> {
        self.buffers
            .get(buffer_idx as usize)
            .cloned()
            .ok_or_else(|| {
                vortex_err!(
                    "Buffer index {buffer_idx} out of range for {} buffers",
                    self.buffers.len()
                )
            })
    }

    /// Returns all buffers for the current array node.
    ///
    /// If buffer indices are contiguous, returns a zero-copy borrowed slice.
    /// Otherwise falls back to collecting each buffer individually.
    fn collect_buffers(&self) -> VortexResult<Cow<'_, [BufferHandle]>> {
        let Some(fb_buffers) = self.flatbuffer().buffers() else {
            return Ok(Cow::Borrowed(&[]));
        };
        let count = fb_buffers.len();
        if count == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let start = fb_buffers.get(0) as usize;
        let contiguous = fb_buffers
            .iter()
            .enumerate()
            .all(|(i, idx)| start.checked_add(i) == Some(idx as usize));
        if contiguous {
            let end = start.checked_add(count).ok_or_else(|| {
                vortex_err!(
                    "buffer index range starting at {start} with {count} buffers overflows usize"
                )
            })?;
            return self.buffers.get(start..end).map_or_else(
                || {
                    vortex_bail!(
                        "buffer indices {}..{} out of range for {} buffers",
                        start,
                        end,
                        self.buffers.len()
                    )
                },
                |slice| Ok(Cow::Borrowed(slice)),
            );
        }

        fb_buffers
            .iter()
            .map(|buffer_idx| self.resolve_buffer(buffer_idx))
            .collect::<VortexResult<Vec<_>>>()
            .map(Cow::Owned)
    }
}

impl SerializedArray {
    /// Returns the buffer lengths as stored in the flatbuffer metadata.
    ///
    /// This reads the buffer descriptors from the flatbuffer, which contain the
    /// serialized length of each buffer. This is useful for displaying buffer sizes
    /// without needing to access the actual buffer data.
    pub fn buffer_lengths(&self) -> Vec<usize> {
        let fb_array = root::<fba::Array>(self.flatbuffer.as_ref())
            .vortex_expect("SerializedArray flatbuffer must be a valid Array");
        fb_array
            .buffers()
            .map(|buffers| buffers.iter().map(|b| b.length() as usize).collect())
            .unwrap_or_default()
    }

    /// Validate and align the array tree flatbuffer, returning the aligned buffer and root location.
    fn validate_array_tree(array_tree: impl Into<ByteBuffer>) -> VortexResult<(FlatBuffer, usize)> {
        let fb_buffer = FlatBuffer::align_from(array_tree.into());
        let fb_array = root::<fba::Array>(fb_buffer.as_ref())?;
        let fb_root = fb_array
            .root()
            .ok_or_else(|| vortex_err!("Array must have a root node"))?;
        let flatbuffer_loc = fb_root._tab.loc();
        Ok((fb_buffer, flatbuffer_loc))
    }

    /// Create an [`SerializedArray`] from a pre-existing array tree flatbuffer and pre-resolved buffer
    /// handles.
    ///
    /// The caller is responsible for resolving buffers from whatever source (device segments, host
    /// overrides, or a mix). The buffers must be in the same order as the `Array.buffers` descriptor
    /// list in the flatbuffer.
    pub fn from_flatbuffer_with_buffers(
        array_tree: impl Into<ByteBuffer>,
        buffers: Vec<BufferHandle>,
    ) -> VortexResult<Self> {
        let (flatbuffer, flatbuffer_loc) = Self::validate_array_tree(array_tree)?;
        Ok(SerializedArray {
            flatbuffer,
            flatbuffer_loc,
            buffers: buffers.into(),
        })
    }

    /// Create an [`SerializedArray`] from a raw array tree flatbuffer (metadata only).
    ///
    /// This constructor creates a `SerializedArray` with no buffer data, useful for
    /// inspecting the metadata when the actual buffer data is not needed
    /// (e.g., displaying buffer sizes from inlined array tree metadata).
    ///
    /// Note: Calling `buffer()` on the returned `SerializedArray` will fail since
    /// no actual buffer data is available.
    pub fn from_array_tree(array_tree: impl Into<ByteBuffer>) -> VortexResult<Self> {
        let (flatbuffer, flatbuffer_loc) = Self::validate_array_tree(array_tree)?;
        Ok(SerializedArray {
            flatbuffer,
            flatbuffer_loc,
            buffers: Arc::new([]),
        })
    }

    /// Returns the root ArrayNode flatbuffer.
    fn flatbuffer(&self) -> fba::ArrayNode<'_> {
        unsafe { fba::ArrayNode::follow(self.flatbuffer.as_ref(), self.flatbuffer_loc) }
    }

    /// Returns a new [`SerializedArray`] with the given node as the root
    fn with_root(&self, root: fba::ArrayNode) -> Self {
        let mut this = self.clone();
        this.flatbuffer_loc = root._tab.loc();
        this
    }

    /// Create an [`SerializedArray`] from a pre-existing flatbuffer (ArrayNode) and a segment containing
    /// only the data buffers (without the flatbuffer suffix).
    ///
    /// This is used when the flatbuffer is stored separately in layout metadata (e.g., when
    /// `FLAT_LAYOUT_INLINE_ARRAY_NODE` is enabled).
    pub fn from_flatbuffer_and_segment(
        array_tree: ByteBuffer,
        segment: BufferHandle,
    ) -> VortexResult<Self> {
        // HashMap::new doesn't allocate when empty, so this has no overhead
        Self::from_flatbuffer_and_segment_with_overrides(array_tree, segment, &HashMap::new())
    }

    /// Create an [`SerializedArray`] from a pre-existing flatbuffer (ArrayNode) and a segment,
    /// substituting host-resident buffer overrides for specific buffer indices.
    ///
    /// Buffers whose index appears in `buffer_overrides` are resolved from the provided
    /// host data instead of the segment. All other buffers are sliced from the segment
    /// using the padding and alignment described in the flatbuffer.
    pub fn from_flatbuffer_and_segment_with_overrides(
        array_tree: ByteBuffer,
        segment: BufferHandle,
        buffer_overrides: &HashMap<u32, ByteBuffer>,
    ) -> VortexResult<Self> {
        // We align each buffer individually, so we remove alignment requirements on the segment
        // for host-resident buffers. Device buffers are sliced directly.
        let segment = segment.ensure_aligned(Alignment::none())?;

        // this can't return the validated array because there is no lifetime to give it, so we
        // need to cast it below, which is safe.
        let (fb_buffer, flatbuffer_loc) = Self::validate_array_tree(array_tree)?;
        // SAFETY: fb_buffer was already validated by validate_array_tree above.
        let fb_array = unsafe { fba::root_as_array_unchecked(fb_buffer.as_ref()) };

        let mut offset = 0usize;
        let buffers = fb_array
            .buffers()
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(idx, fb_buf)| {
                let idx = u32::try_from(idx).vortex_expect("buffer count must fit in u32");

                // The padding, length, and resulting offsets all come from the flatbuffer, which
                // may be corrupt. Use checked arithmetic so malformed metadata returns a
                // `VortexError` rather than panicking (see issue #8819).
                let buffer_len = fb_buf.length() as usize;
                let start = offset
                    .checked_add(fb_buf.padding() as usize)
                    .ok_or_else(|| {
                        vortex_err!("Buffer {idx} offset overflows when adding its padding")
                    })?;
                let end = start.checked_add(buffer_len).ok_or_else(|| {
                    vortex_err!("Buffer {idx} offset overflows when adding its length")
                })?;

                // The alignment exponent comes from the flatbuffer and may be corrupt, so validate
                // it rather than panicking on a too-large shift (see issue #8819).
                let alignment =
                    Alignment::try_from_untrusted_exponent(fb_buf.alignment_exponent())?;
                let handle = if let Some(host_data) = buffer_overrides.get(&idx) {
                    BufferHandle::new_host(host_data.clone()).ensure_aligned(alignment)?
                } else {
                    // Bounds-check against the segment so an out-of-range buffer returns a
                    // `VortexError` rather than panicking when slicing (see issue #8819).
                    if end > segment.len() {
                        vortex_bail!(
                            "Buffer {idx} at offset {start} with length {buffer_len} is out of \
                             bounds of the {}-byte segment",
                            segment.len(),
                        );
                    }
                    segment.slice(start..end).ensure_aligned(alignment)?
                };

                offset = end;
                Ok(handle)
            })
            .collect::<VortexResult<Arc<[_]>>>()?;

        Ok(SerializedArray {
            flatbuffer: fb_buffer,
            flatbuffer_loc,
            buffers,
        })
    }
}

struct SerializedArrayChildren<'a> {
    ser: SerializedArrayView<'a>,
    ctx: &'a ReadContext,
    session: &'a VortexSession,
    plugins: &'a HashMap<ArrayId, ArrayPluginRef>,
}

impl ArrayChildren for SerializedArrayChildren<'_> {
    fn get(&self, index: usize, dtype: &DType, len: usize) -> VortexResult<ArrayRef> {
        self.ser
            .child(index)?
            .decode(dtype, len, self.ctx, self.session, self.plugins)
    }

    fn len(&self) -> usize {
        self.ser.nchildren()
    }
}

impl TryFrom<ByteBuffer> for SerializedArray {
    type Error = VortexError;

    fn try_from(value: ByteBuffer) -> Result<Self, Self::Error> {
        // The final 4 bytes contain the length of the flatbuffer.
        if value.len() < 4 {
            vortex_bail!("SerializedArray buffer is too short");
        }

        // We align each buffer individually, so we remove alignment requirements on the buffer.
        let value = value.aligned(Alignment::none());

        let fb_length = u32::try_from_le_bytes(&value.as_slice()[value.len() - 4..])? as usize;
        let Some(fb_offset) = (value.len() - 4).checked_sub(fb_length) else {
            vortex_bail!("SerializedArray buffer is too short for flatbuffer");
        };

        let array_tree = value.slice(fb_offset..value.len() - 4);
        let segment = BufferHandle::new_host(value.slice(0..fb_offset));

        Self::from_flatbuffer_and_segment(array_tree, segment)
    }
}

impl TryFrom<BufferHandle> for SerializedArray {
    type Error = VortexError;

    fn try_from(value: BufferHandle) -> Result<Self, Self::Error> {
        Self::try_from(value.try_to_host_sync()?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::vortex_ensure;
    use vortex_error::vortex_ensure_eq;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::*;
    use crate::ArrayPlugin;
    use crate::ArrayVTable;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::Bool;
    use crate::arrays::BoolArray;
    use crate::arrays::DictArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::ListArray;
    use crate::arrays::ListViewArray;
    use crate::arrays::MaskedArray;
    use crate::arrays::Primitive;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::RunEnd;
    use crate::arrays::Struct;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinArray;
    use crate::arrays::VarBinViewArray;
    use crate::assert_arrays_eq;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::session::ArraySession;
    use crate::test_harness::assert_decode_rejects_non_nullable;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    static SERIALIZER_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn old_primitive_id() -> ArrayId {
        ArrayVTable::id(&Primitive)
    }

    fn new_primitive_id() -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.test.primitive_v2");
        *ID
    }

    #[derive(Debug)]
    struct VersionedPrimitivePlugin;

    impl ArrayPlugin for VersionedPrimitivePlugin {
        fn id(&self) -> ArrayId {
            old_primitive_id()
        }

        fn read_ids(&self) -> Vec<ArrayId> {
            vec![old_primitive_id(), new_primitive_id()]
        }

        fn write_ids(&self) -> Vec<ArrayId> {
            vec![old_primitive_id(), new_primitive_id()]
        }

        fn serialized_id(
            &self,
            array: &ArrayRef,
            _session: &VortexSession,
        ) -> VortexResult<Option<ArrayId>> {
            vortex_ensure_eq!(
                array.encoding_id(),
                self.id(),
                "versioned primitive serializer received a different encoding",
            );

            let serialized_id = if array.len() <= 4 {
                old_primitive_id()
            } else {
                new_primitive_id()
            };

            Ok(Some(serialized_id))
        }

        fn serialize(
            &self,
            array: &ArrayRef,
            _session: &VortexSession,
        ) -> VortexResult<Option<ArraySerialization>> {
            vortex_ensure_eq!(
                array.encoding_id(),
                self.id(),
                "versioned primitive serializer received a different encoding",
            );

            let serialized_id = if array.len() <= 4 {
                old_primitive_id()
            } else {
                new_primitive_id()
            };

            Ok(Some(ArraySerialization::from_array(
                serialized_id,
                array,
                vec![],
            )))
        }

        fn deserialize(
            &self,
            parts: ArrayDeserialization<'_>,
            session: &VortexSession,
        ) -> VortexResult<ArrayRef> {
            vortex_ensure!(
                parts.serialized_id == old_primitive_id()
                    || parts.serialized_id == new_primitive_id(),
                "versioned primitive deserializer does not recognize {}",
                parts.serialized_id,
            );
            vortex_ensure!(
                parts.serialized_id != old_primitive_id() || parts.len <= 4,
                "old primitive wire ID cannot represent length {}",
                parts.len,
            );
            ArrayPlugin::deserialize(
                &Primitive,
                ArrayDeserialization::new(
                    old_primitive_id(),
                    parts.dtype,
                    parts.len,
                    parts.metadata,
                    parts.buffers,
                    parts.children,
                ),
                session,
            )
        }
    }

    #[derive(Debug)]
    struct CountingVersionedPrimitivePlugin;

    impl ArrayPlugin for CountingVersionedPrimitivePlugin {
        fn id(&self) -> ArrayId {
            VersionedPrimitivePlugin.id()
        }

        fn read_ids(&self) -> Vec<ArrayId> {
            VersionedPrimitivePlugin.read_ids()
        }

        fn write_ids(&self) -> Vec<ArrayId> {
            VersionedPrimitivePlugin.write_ids()
        }

        fn serialized_id(
            &self,
            array: &ArrayRef,
            session: &VortexSession,
        ) -> VortexResult<Option<ArrayId>> {
            VersionedPrimitivePlugin.serialized_id(array, session)
        }

        fn serialize(
            &self,
            array: &ArrayRef,
            session: &VortexSession,
        ) -> VortexResult<Option<ArraySerialization>> {
            SERIALIZER_CALLS.fetch_add(1, Ordering::Relaxed);
            VersionedPrimitivePlugin.serialize(array, session)
        }

        fn deserialize(
            &self,
            parts: ArrayDeserialization<'_>,
            session: &VortexSession,
        ) -> VortexResult<ArrayRef> {
            VersionedPrimitivePlugin.deserialize(parts, session)
        }
    }

    fn versioned_primitive_session() -> VortexSession {
        let session = VortexSession::empty();
        session.arrays().register(VersionedPrimitivePlugin);
        session
    }

    fn restricted_context(ids: &[ArrayId]) -> ArrayContext {
        ArrayContext::new(ids.to_vec()).with_allowed_ids(ids.iter().copied().collect())
    }

    fn serialize_blob(
        array: &ArrayRef,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<ByteBuffer> {
        let mut blob = ByteBufferMut::empty();
        for buffer in array.serialize(ctx, session, &SerializeOptions::default())? {
            blob.extend_from_slice(buffer.as_ref());
        }

        Ok(blob.freeze())
    }

    fn fallback_round_trip(
        array: &ArrayRef,
        allowed: &[ArrayId],
        session: &VortexSession,
    ) -> VortexResult<(ArrayRef, Vec<ArrayId>)> {
        let ctx = ArrayContext::empty().with_allowed_ids(allowed.iter().copied().collect());
        let mut blob = ByteBufferMut::empty();
        for buffer in array.serialize_with_fallback(&ctx, session, &SerializeOptions::default())? {
            blob.extend_from_slice(buffer.as_ref());
        }

        let ids = ctx.to_ids();
        let decoded = SerializedArray::try_from(blob.freeze())?.decode(
            array.dtype(),
            array.len(),
            &ReadContext::new(ids.clone()),
            session,
        )?;

        Ok((decoded, ids))
    }

    #[vortex_hegel::test]
    fn nested_decodes_outlive_serialized_owners(tc: TestCase) {
        let values = tc.draw(
            gs::vecs(gs::optional(gs::integers::<i32>()))
                .min_size(1)
                .max_size(8),
        );
        let codes = tc.draw(
            gs::vecs(gs::optional(
                gs::integers::<u32>().max_value(u32::try_from(values.len()).unwrap() - 1),
            ))
            .max_size(64),
        );
        let len = codes.len();
        let mut array = DictArray::try_new(
            PrimitiveArray::from_option_iter(codes.iter().copied()).into_array(),
            PrimitiveArray::from_option_iter(values.iter().copied()).into_array(),
        )
        .unwrap()
        .into_array();
        let mut expected = PrimitiveArray::from_option_iter(
            codes
                .iter()
                .map(|code| code.and_then(|index| values[index as usize])),
        )
        .into_array();

        for depth in 0..tc.draw(gs::integers::<usize>().max_value(3)) {
            let sibling =
                PrimitiveArray::from_iter((0..len).map(|i| (i + depth) as i64)).into_array();
            let validity = Validity::Array(
                BoolArray::from_iter(tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len)))
                    .into_array(),
            );
            let wrap = |child| {
                StructArray::try_from_iter_with_validity(
                    [("sibling", sibling.clone()), ("nested", child)],
                    validity.clone(),
                )
                .unwrap()
                .into_array()
            };
            array = wrap(array);
            expected = wrap(expected);
        }

        let sibling = BoolArray::from_iter((0..len).map(|i| i % 2 == 0)).into_array();
        let parent = StructArray::from_fields(&[("sibling", sibling.clone()), ("payload", array)])
            .unwrap()
            .into_array();
        let parent_expected =
            StructArray::from_fields(&[("sibling", sibling), ("payload", expected.clone())])
                .unwrap()
                .into_array();

        for owned_child in [false, true] {
            let write_ctx = ArrayContext::empty();
            let serialized = {
                let root = SerializedArray::try_from(
                    serialize_blob(&parent, &write_ctx, &SESSION).unwrap(),
                )
                .unwrap();
                if owned_child { root.child(1) } else { root }
            };
            let expected = if owned_child {
                &expected
            } else {
                &parent_expected
            };
            let decoded = serialized
                .decode(
                    expected.dtype(),
                    len,
                    &ReadContext::new(write_ctx.to_ids()),
                    &SESSION,
                )
                .unwrap();
            drop(serialized);
            assert_arrays_eq!(decoded, expected, &mut SESSION.create_execution_ctx());
        }
    }

    #[test]
    fn serialization_preserves_plugin_selected_old_wire_id() -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrays().register(CountingVersionedPrimitivePlugin);
        let ctx = restricted_context(&[old_primitive_id(), new_primitive_id()]);
        let array = PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array();

        SERIALIZER_CALLS.store(0, Ordering::Relaxed);
        let serialized = SerializedArray::try_from(serialize_blob(&array, &ctx, &session)?)?;
        assert_eq!(SERIALIZER_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(
            ReadContext::new(ctx.to_ids()).resolve(serialized.encoding_id()),
            Some(old_primitive_id())
        );
        let decoded = serialized.decode(
            array.dtype(),
            array.len(),
            &ReadContext::new(ctx.to_ids()),
            &session,
        )?;
        assert_arrays_eq!(
            decoded,
            PrimitiveArray::from_iter([1i32, 2, 3, 4]),
            &mut session.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn serialization_preserves_plugin_selected_new_wire_id() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let ctx = restricted_context(&[old_primitive_id(), new_primitive_id()]);
        let array = PrimitiveArray::from_iter(0..8i32).into_array();
        let serialized = SerializedArray::try_from(serialize_blob(&array, &ctx, &session)?)?;
        let read_ctx = ReadContext::new(ctx.to_ids());

        assert_eq!(
            read_ctx.resolve(serialized.encoding_id()),
            Some(new_primitive_id())
        );
        let decoded = serialized.decode(array.dtype(), array.len(), &read_ctx, &session)?;
        assert_eq!(decoded.encoding_id(), old_primitive_id());
        assert_arrays_eq!(
            decoded,
            PrimitiveArray::from_iter(0..8i32),
            &mut session.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn serialization_omits_empty_nodes() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let ctx = restricted_context(&[old_primitive_id()]);
        let array = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let serialized = SerializedArray::try_from(serialize_blob(&array, &ctx, &session)?)?;
        let node = serialized.flatbuffer();
        assert!(node.metadata().is_none());
        assert!(node.children().is_none());
        assert!(node.stats().is_none());
        Ok(())
    }

    #[test]
    fn serialization_fails_when_serialized_id_is_not_permitted() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let ctx = restricted_context(&[old_primitive_id()]);
        let array = PrimitiveArray::from_iter(0..8i32).into_array();

        let error = array
            .serialize(&ctx, &session, &SerializeOptions::default())
            .expect_err("the serialized ID is not permitted");
        assert!(error.to_string().contains("not permitted by ctx"));
        Ok(())
    }

    #[test]
    fn serialization_skips_serialize_when_wire_id_is_disallowed() -> VortexResult<()> {
        #[derive(Debug)]
        struct LocalCountingPlugin(Arc<AtomicUsize>);

        impl ArrayPlugin for LocalCountingPlugin {
            fn id(&self) -> ArrayId {
                VersionedPrimitivePlugin.id()
            }

            fn read_ids(&self) -> Vec<ArrayId> {
                VersionedPrimitivePlugin.read_ids()
            }

            fn write_ids(&self) -> Vec<ArrayId> {
                VersionedPrimitivePlugin.write_ids()
            }

            fn serialized_id(
                &self,
                array: &ArrayRef,
                session: &VortexSession,
            ) -> VortexResult<Option<ArrayId>> {
                VersionedPrimitivePlugin.serialized_id(array, session)
            }

            fn serialize(
                &self,
                array: &ArrayRef,
                session: &VortexSession,
            ) -> VortexResult<Option<ArraySerialization>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                VersionedPrimitivePlugin.serialize(array, session)
            }

            fn deserialize(
                &self,
                parts: ArrayDeserialization<'_>,
                session: &VortexSession,
            ) -> VortexResult<ArrayRef> {
                VersionedPrimitivePlugin.deserialize(parts, session)
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let session = VortexSession::empty();
        session
            .arrays()
            .register(LocalCountingPlugin(Arc::clone(&calls)));
        let ctx = restricted_context(&[old_primitive_id()]);
        let array = PrimitiveArray::from_iter(0..8i32).into_array();

        let error = array
            .serialize(&ctx, &session, &SerializeOptions::default())
            .expect_err("the serialized ID is not permitted");
        assert!(error.to_string().contains("not permitted by ctx"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        Ok(())
    }

    #[test]
    fn serialization_rejects_disallowed_leaf_before_interning_ancestors() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let array = StructArray::from_fields(&[
            ("a", BoolArray::from_iter([true; 8]).into_array()),
            ("b", PrimitiveArray::from_iter(0..8i32).into_array()),
        ])?
        .into_array();
        let ctx = ArrayContext::empty().with_allowed_ids(
            [
                ArrayVTable::id(&Struct),
                ArrayVTable::id(&Bool),
                old_primitive_id(),
            ]
            .into_iter()
            .collect(),
        );

        let error = array
            .serialize(&ctx, &session, &SerializeOptions::default())
            .expect_err("the leaf emits a disallowed wire ID");
        assert!(error.to_string().contains("not permitted by ctx"));
        assert!(
            ctx.to_ids().is_empty(),
            "a failed write must not leave ancestor or sibling IDs interned in ctx"
        );

        Ok(())
    }

    #[test]
    fn serialize_with_fallback_executes_only_disallowed_child() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let runend = RunEnd::try_new(
            PrimitiveArray::from_iter([2u32, 5]).into_array(),
            PrimitiveArray::from_iter([10i32, 20]).into_array(),
            &mut exec_ctx,
        )?
        .into_array();
        let array = StructArray::from_fields(&[
            (
                "a",
                BoolArray::from_iter([true, false, true, true, false]).into_array(),
            ),
            ("b", runend),
        ])?
        .into_array();

        let (decoded, ids) = fallback_round_trip(
            &array,
            &[
                ArrayVTable::id(&Struct),
                ArrayVTable::id(&Bool),
                ArrayVTable::id(&Primitive),
            ],
            &SESSION,
        )?;
        assert!(!ids.contains(&ArrayVTable::id(&RunEnd)));
        assert!(ids.contains(&ArrayVTable::id(&Struct)));
        assert!(ids.contains(&ArrayVTable::id(&Bool)));
        assert!(ids.contains(&ArrayVTable::id(&Primitive)));
        assert_arrays_eq!(decoded, array, &mut exec_ctx);

        Ok(())
    }

    #[test]
    fn serialize_with_fallback_rejects_disallowed_canonical_array() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let ctx =
            ArrayContext::empty().with_allowed_ids([old_primitive_id()].into_iter().collect());
        let array = PrimitiveArray::from_iter(0..8i32).into_array();

        let error = array
            .serialize_with_fallback(&ctx, &session, &SerializeOptions::default())
            .expect_err("canonical array with disallowed wire ID cannot fall back");
        assert!(error.to_string().contains("not permitted by ctx"));
        assert!(ctx.to_ids().is_empty());

        Ok(())
    }

    #[test]
    fn serialize_with_fallback_rejects_unsupported_canonical_array() -> VortexResult<()> {
        let session = VortexSession::empty().with_some(ArraySession::empty());
        let ctx = ArrayContext::empty();
        let array = PrimitiveArray::from_iter(0..8i32).into_array();

        let error = array
            .serialize_with_fallback(&ctx, &session, &SerializeOptions::default())
            .expect_err("canonical array without serializer cannot fall back");
        assert!(error.to_string().contains("does not support serialization"));
        assert!(ctx.to_ids().is_empty());

        Ok(())
    }

    #[test]
    fn old_reader_rejects_a_new_serialized_id() -> VortexResult<()> {
        let writer_session = versioned_primitive_session();
        let ctx = restricted_context(&[new_primitive_id()]);
        let array = PrimitiveArray::from_iter(0..8i32).into_array();
        let serialized = SerializedArray::try_from(serialize_blob(&array, &ctx, &writer_session)?)?;
        let read_ctx = ReadContext::new(ctx.to_ids());

        let error = serialized
            .decode(array.dtype(), array.len(), &read_ctx, &SESSION)
            .expect_err("an old reader must not recognize the new wire ID");
        assert!(error.to_string().contains("Unknown encoding"));
        Ok(())
    }

    #[test]
    fn deserializer_enforces_the_exact_wire_id_contract() -> VortexResult<()> {
        let session = versioned_primitive_session();
        let write_ctx = restricted_context(&[new_primitive_id()]);
        let array = PrimitiveArray::from_iter(0..8i32).into_array();
        let serialized = SerializedArray::try_from(serialize_blob(&array, &write_ctx, &session)?)?;

        // Interpret the encoded index as the old ID to simulate a file that uses the old tag for
        // a representation outside that tag's frozen contract.
        let error = serialized
            .decode(
                array.dtype(),
                array.len(),
                &ReadContext::new([old_primitive_id()]),
                &session,
            )
            .expect_err("the old wire contract must be enforced by the current deserializer");
        assert!(error.to_string().contains("old primitive wire ID"));
        Ok(())
    }

    /// A corrupt array tree can declare a buffer that extends past the backing segment. Slicing
    /// such a buffer must return a [`VortexError`] rather than panicking (see issue #8819).
    #[test]
    fn from_flatbuffer_and_segment_rejects_out_of_bounds_buffer() -> VortexResult<()> {
        let array_ctx = ArrayContext::empty();

        // Serialize a simple array so we have a valid array tree flatbuffer whose declared buffer
        // lengths describe the trailing data segment.
        let serialized = PrimitiveArray::from_iter([1i32, 2, 3, 4])
            .into_array()
            .serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;

        let mut concat = ByteBufferMut::empty();
        for buf in serialized {
            concat.extend_from_slice(buf.as_ref());
        }
        let value = concat.freeze().aligned(Alignment::none());

        // Split the blob into the trailing flatbuffer and the leading data segment, mirroring
        // `SerializedArray::try_from`.
        let fb_length = u32::try_from_le_bytes(&value.as_slice()[value.len() - 4..])? as usize;
        let fb_offset = value.len() - 4 - fb_length;
        assert!(
            fb_offset > 0,
            "the array must have at least one data buffer"
        );
        let array_tree = value.slice(fb_offset..fb_offset + fb_length);

        // Truncate the data segment by one byte so the declared buffer no longer fits.
        let truncated = BufferHandle::new_host(value.slice(0..fb_offset - 1));

        let Some(err) = SerializedArray::from_flatbuffer_and_segment(array_tree, truncated).err()
        else {
            vortex_bail!("out-of-bounds buffer must be rejected");
        };
        assert!(
            err.to_string().contains("out of bounds"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    /// A corrupt array tree can declare a buffer alignment of up to 2^63, which the copy that
    /// satisfies it allocates as slack. It must be rejected (see issue #8819).
    #[test]
    fn from_flatbuffer_and_segment_rejects_excessive_buffer_alignment() -> VortexResult<()> {
        // Padding and length fit the segment exactly, so the exponent is the only defect.
        // `validate_array_tree` only requires a root node to be present, so an empty one will do.
        let mut fbb = FlatBufferBuilder::new();
        let fb_root = fba::ArrayNode::create(&mut fbb, &fba::ArrayNodeArgs::default());
        let fb_buffers = fbb.create_vector(&[fba::Buffer::new(0, 40, Compression::None, 4)]);
        let fb_array = fba::Array::create(
            &mut fbb,
            &fba::ArrayArgs {
                root: Some(fb_root),
                buffers: Some(fb_buffers),
            },
        );
        fbb.finish_minimal(fb_array);
        let (fb_vec, fb_start) = fbb.collapse();
        let fb_end = fb_vec.len();
        let array_tree = ByteBuffer::from(fb_vec).slice(fb_start..fb_end);

        let segment = BufferHandle::new_host(ByteBuffer::from(vec![0u8; 4]));
        let Some(err) = SerializedArray::from_flatbuffer_and_segment(array_tree, segment).err()
        else {
            vortex_bail!("excessive buffer alignment must be rejected");
        };
        assert!(
            err.to_string().contains("exceeds"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[test]
    fn decode_rejects_validity_child_on_non_nullable_dtype() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = Validity::from_iter([true, false]);
        let arrays = [
            BoolArray::from_iter([Some(true), None]).into_array(),
            VarBinViewArray::from_iter_nullable_str([Some("a"), None]).into_array(),
            VarBinArray::from_iter([Some("a"), None], DType::Utf8(Nullability::Nullable))
                .into_array(),
            ListArray::try_new(
                PrimitiveArray::from_iter([1i32, 2]).into_array(),
                PrimitiveArray::from_iter([0u32, 2, 2]).into_array(),
                validity.clone(),
                &mut ctx,
            )?
            .into_array(),
            ListViewArray::try_new(
                PrimitiveArray::from_iter([1i32, 2]).into_array(),
                PrimitiveArray::from_iter([0u32, 0]).into_array(),
                PrimitiveArray::from_iter([2u32, 0]).into_array(),
                validity.clone(),
                &mut ctx,
            )?
            .into_array(),
            FixedSizeListArray::try_new(
                PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array(),
                2,
                validity.clone(),
                2,
            )?
            .into_array(),
            StructArray::try_new(
                FieldNames::from(["a"]),
                vec![PrimitiveArray::from_iter([1i32, 2]).into_array()],
                2,
                validity.clone(),
            )?
            .into_array(),
            MaskedArray::try_new(
                PrimitiveArray::from_iter([1i32, 2]).into_array(),
                validity,
                &mut ctx,
            )?
            .into_array(),
        ];

        for array in arrays {
            assert_decode_rejects_non_nullable(&array, &SESSION)?;
        }

        Ok(())
    }

    fn build_corrupt_serialized_array(
        build_root: impl for<'a> FnOnce(&mut FlatBufferBuilder<'a>) -> WIPOffset<fba::ArrayNode<'a>>,
        buffers: Vec<BufferHandle>,
    ) -> VortexResult<SerializedArray> {
        let mut fbb = FlatBufferBuilder::new();
        let fb_root = build_root(&mut fbb);
        let fb_array = fba::Array::create(
            &mut fbb,
            &fba::ArrayArgs {
                root: Some(fb_root),
                buffers: None,
            },
        );
        fbb.finish_minimal(fb_array);
        let (fb_vec, fb_start) = fbb.collapse();
        let fb_end = fb_vec.len();
        let array_tree = ByteBuffer::from(fb_vec).slice(fb_start..fb_end);
        SerializedArray::from_flatbuffer_with_buffers(array_tree, buffers)
    }

    #[test]
    fn decode_rejects_missing_or_truncated_children() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let runend = RunEnd::try_new(
            PrimitiveArray::from_iter([2u32, 5]).into_array(),
            PrimitiveArray::from_iter([10i32, 20]).into_array(),
            &mut exec_ctx,
        )?
        .into_array();

        let write_ctx = ArrayContext::empty();
        let valid = SerializedArray::try_from(serialize_blob(&runend, &write_ctx, &SESSION)?)?;
        let read_ctx = ReadContext::new(write_ctx.to_ids());
        let runend_encoding = valid.encoding_id();
        let runend_metadata = valid.metadata().to_vec();
        let ends_encoding = valid.child(0).encoding_id();
        let ends_buffer = valid.child(0).buffer(0)?;

        // Case 1: flatbuffer omits the `children` vector entirely.
        let omitted_children = build_corrupt_serialized_array(
            |fbb| {
                let metadata = fbb.create_vector(&runend_metadata);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: runend_encoding,
                        metadata: Some(metadata),
                        children: None,
                        buffers: None,
                        stats: None,
                    },
                )
            },
            vec![],
        )?;
        let err = omitted_children
            .decode(runend.dtype(), runend.len(), &read_ctx, &SESSION)
            .expect_err("omitted children vector must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid child index 0 for array with 0 children"),
        );

        // Case 2: flatbuffer carries an explicit empty `children` vector (issue #13332).
        let empty_children = build_corrupt_serialized_array(
            |fbb| {
                let metadata = fbb.create_vector(&runend_metadata);
                let children = fbb.create_vector::<WIPOffset<fba::ArrayNode<'_>>>(&[]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: runend_encoding,
                        metadata: Some(metadata),
                        children: Some(children),
                        buffers: None,
                        stats: None,
                    },
                )
            },
            vec![],
        )?;
        let err = empty_children
            .decode(runend.dtype(), runend.len(), &read_ctx, &SESSION)
            .expect_err("empty children vector must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid child index 0 for array with 0 children"),
        );

        // Case 3: flatbuffer has only the `ends` child, missing `values` at index 1.
        let truncated_children = build_corrupt_serialized_array(
            |fbb| {
                let ends_buffers = fbb.create_vector(&[0u16]);
                let ends_node = fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: ends_encoding,
                        metadata: None,
                        children: None,
                        buffers: Some(ends_buffers),
                        stats: None,
                    },
                );
                let metadata = fbb.create_vector(&runend_metadata);
                let children = fbb.create_vector(&[ends_node]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: runend_encoding,
                        metadata: Some(metadata),
                        children: Some(children),
                        buffers: None,
                        stats: None,
                    },
                )
            },
            vec![ends_buffer],
        )?;
        let err = truncated_children
            .decode(runend.dtype(), runend.len(), &read_ctx, &SESSION)
            .expect_err("truncated children vector must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid child index 1 for array with 1 children"),
        );

        Ok(())
    }

    #[test]
    fn buffer_rejects_out_of_bounds_indices() -> VortexResult<()> {
        let buf = BufferHandle::new_host(ByteBuffer::from(vec![0u8; 4]));

        let omitted_buffers = build_corrupt_serialized_array(
            |fbb| fba::ArrayNode::create(fbb, &fba::ArrayNodeArgs::default()),
            vec![],
        )?;
        let err = omitted_buffers
            .buffer(0)
            .expect_err("omitted buffers vector must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid buffer index 0 for array with 0 buffers"),
        );

        let empty_buffers = build_corrupt_serialized_array(
            |fbb| {
                let buffers = fbb.create_vector::<u16>(&[]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        buffers: Some(buffers),
                        ..Default::default()
                    },
                )
            },
            vec![],
        )?;
        let err = empty_buffers
            .buffer(0)
            .expect_err("empty buffers vector must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid buffer index 0 for array with 0 buffers"),
        );

        let single_buffer = build_corrupt_serialized_array(
            |fbb| {
                let buffers = fbb.create_vector(&[0u16]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        buffers: Some(buffers),
                        ..Default::default()
                    },
                )
            },
            vec![buf.clone()],
        )?;
        let err = single_buffer
            .buffer(1)
            .expect_err("out-of-bounds node buffer index must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Invalid buffer index 1 for array with 1 buffers"),
        );

        let invalid_backing_idx = build_corrupt_serialized_array(
            |fbb| {
                let buffers = fbb.create_vector(&[0u16, 2u16]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        buffers: Some(buffers),
                        ..Default::default()
                    },
                )
            },
            vec![buf],
        )?;
        assert_eq!(invalid_backing_idx.buffer(0)?.len(), 4);
        let err = invalid_backing_idx
            .buffer(1)
            .expect_err("out-of-range backing buffer index must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Buffer index 2 out of range for 1 buffers"),
        );

        Ok(())
    }

    #[test]
    fn decode_rejects_out_of_range_buffer_indices() -> VortexResult<()> {
        let buf = BufferHandle::new_host(ByteBuffer::from(vec![0u8; 4]));
        let read_ctx = ReadContext::new([ArrayVTable::id(&Primitive)]);
        let dtype = PrimitiveArray::from_iter([0i32]).dtype().clone();

        let contiguous_oob = build_corrupt_serialized_array(
            |fbb| {
                let buffers = fbb.create_vector(&[0u16, 1u16]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: 0,
                        buffers: Some(buffers),
                        ..Default::default()
                    },
                )
            },
            vec![buf.clone()],
        )?;
        let err = contiguous_oob
            .decode(&dtype, 1, &read_ctx, &SESSION)
            .expect_err("contiguous out-of-range buffers must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("buffer indices 0..2 out of range for 1 buffers"),
        );

        let non_contiguous_oob = build_corrupt_serialized_array(
            |fbb| {
                let buffers = fbb.create_vector(&[2u16, 0u16]);
                fba::ArrayNode::create(
                    fbb,
                    &fba::ArrayNodeArgs {
                        encoding: 0,
                        buffers: Some(buffers),
                        ..Default::default()
                    },
                )
            },
            vec![buf],
        )?;
        let err = non_contiguous_oob
            .decode(&dtype, 1, &read_ctx, &SESSION)
            .expect_err("non-contiguous out-of-range buffers must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("Buffer index 2 out of range for 1 buffers"),
        );

        Ok(())
    }

    #[test]
    fn try_from_rejects_corrupt_flatbuffer_length() {
        let err = SerializedArray::try_from(ByteBuffer::from(u32::MAX.to_le_bytes().to_vec()))
            .expect_err("oversized flatbuffer length must return an error");
        assert_eq!(
            err.to_string().lines().next(),
            Some("SerializedArray buffer is too short for flatbuffer"),
        );
    }
}
