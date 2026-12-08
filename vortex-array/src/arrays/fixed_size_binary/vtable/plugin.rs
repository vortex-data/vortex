// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`FixedSizeBinary`].

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArraySlotsExt;
use crate::dtype::DType;
use crate::validity::Validity;

/// Serialized metadata for `vortex.fixed_size_binary`.
///
/// The only buffer holds the values, `byte_width` bytes per row, where the dtype gives the byte
/// width. The validity child comes first when `has_validity` is set. A nullable array without a
/// validity child is all valid.
///
/// Readers require the children that the metadata declares and ignore any that follow. A later
/// writer may append a child under this ID only if decoding without it still yields the same
/// values. A child or metadata field that changes the decoded values needs a new encoding ID.
#[derive(Clone, prost::Message)]
struct FixedSizeBinaryMetadata {
    /// Whether the children start with a validity child.
    #[prost(bool, tag = "1")]
    has_validity: bool,
}

impl ArrayPlugin for FixedSizeBinary {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "FixedSizeBinary plugin cannot serialize an array of another encoding",
        );
        let metadata = FixedSizeBinaryMetadata {
            has_validity: array.as_::<FixedSizeBinary>().validity_child().is_some(),
        };
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array,
            metadata.encode_to_vec(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "FixedSizeBinary plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        let metadata = FixedSizeBinaryMetadata::decode(metadata)?;
        let DType::FixedSizeBinary(byte_width, nullability) = dtype else {
            vortex_bail!("FixedSizeBinaryArray requires a fixed-size binary dtype, got {dtype}");
        };
        let [values] = buffers else {
            vortex_bail!(
                "FixedSizeBinaryArray expects 1 buffer, got {}",
                buffers.len()
            );
        };
        vortex_ensure_eq!(
            values.len(),
            FixedSizeBinaryArray::checked_values_len(len, *byte_width)?,
            "FixedSizeBinaryArray values must contain {byte_width} bytes per row",
        );

        // Check declared alignment on the wire (matching `Primitive`), not just pointer alignment.
        let required = FixedSizeBinaryArray::required_alignment(*byte_width);
        vortex_ensure!(
            values.is_aligned_to(required),
            "FixedSizeBinaryArray values buffer must be aligned to {required} for byte width {byte_width}, got {}",
            values.alignment(),
        );

        vortex_ensure!(
            !metadata.has_validity || nullability.is_nullable(),
            "FixedSizeBinaryArray validity child requires a nullable dtype, got {dtype}"
        );
        let required_children = usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required_children,
            "FixedSizeBinaryArray expects at least {required_children} children, got {}",
            children.len()
        );

        let validity = if metadata.has_validity {
            Validity::Array(children.get(0, &Validity::DTYPE, len)?)
        } else {
            Validity::from(*nullability)
        };
        Ok(
            FixedSizeBinaryArray::try_new_handle(values.clone(), *byte_width, validity, len)?
                .into_array(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use prost::Message;
    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::FixedSizeBinaryMetadata;
    use crate::ArrayContext;
    use crate::ArrayDeserialization;
    use crate::ArrayPlugin;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::FixedSizeBinary;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::serde::SerializeOptions;
    use crate::serde::SerializedArray;
    use crate::test_harness::check_metadata;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Deserializes `vortex.fixed_size_binary` parts of `len` rows of `dtype`.
    fn deserialize(
        dtype: &DType,
        len: usize,
        has_validity: bool,
        buffers: &[BufferHandle],
        children: &[ArrayRef],
    ) -> VortexResult<ArrayRef> {
        let metadata = FixedSizeBinaryMetadata { has_validity }.encode_to_vec();
        FixedSizeBinary.deserialize(
            ArrayDeserialization::new(
                ArrayPlugin::id(&FixedSizeBinary),
                dtype,
                len,
                &metadata,
                buffers,
                &children,
            ),
            &SESSION,
        )
    }

    fn values(bytes: &[u8]) -> BufferHandle {
        BufferHandle::new_host(ByteBuffer::copy_from(bytes))
    }

    fn aligned_values(bytes: &[u8], byte_width: u32) -> BufferHandle {
        BufferHandle::new_host(ByteBuffer::copy_from_aligned(
            bytes,
            FixedSizeBinaryArray::required_alignment(byte_width),
        ))
    }

    fn validity() -> ArrayRef {
        BoolArray::from_iter([true, false, true]).into_array()
    }

    #[rstest]
    #[case::slice(|array: ArrayRef| array.slice(1..3))]
    #[case::mask(|array: ArrayRef| array.mask(validity()))]
    fn serde_round_trip_after_buffer_rewrite(
        #[case] reduce: fn(ArrayRef) -> VortexResult<ArrayRef>,
    ) -> VortexResult<()> {
        let alignment = Alignment::new(4);
        let values = ByteBuffer::copy_from_aligned(b"abcdefghijkl", alignment);
        let array = FixedSizeBinaryArray::try_new(values.clone(), 4, Validity::NonNullable, 3)?
            .into_array();
        let rewritten = values.aligned(Alignment::none());

        // SAFETY: Only the buffer's declared alignment changes; the bytes are identical.
        let array = unsafe { array.with_buffers([BufferHandle::new_host(rewritten)])? };

        serde_round_trip(reduce(array)?)
    }

    #[rstest]
    #[case::non_nullable(FixedSizeBinaryArray::from_iter([b"ab", b"cd", b"ef"], 2).into_array())]
    #[case::validity_child(FixedSizeBinaryArray::from_option_iter(
        [Some(b"abc"), None, Some(b"xyz")],
        3,
    ).into_array())]
    #[case::no_validity_child(FixedSizeBinaryArray::new(
        ByteBuffer::copy_from(b"abcd"),
        2,
        Validity::AllValid,
        2,
    ).into_array())]
    #[case::zero_width(FixedSizeBinaryArray::from_option_iter(
        [Some(b""), None, Some(b"")],
        0,
    ).into_array())]
    #[case::empty(FixedSizeBinaryArray::from_option_iter(
        std::iter::empty::<Option<[u8; 3]>>(),
        3,
    ).into_array())]
    #[case::sliced(FixedSizeBinaryArray::from_option_iter(
        [Some(b"abcd"), None, Some(b"efgh"), Some(b"ijkl"), None],
        4,
    ).into_array().slice(1..4).vortex_expect("slice in bounds"))]
    fn serde_round_trip(#[case] array: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Slices are lazy, so execute to serialize the sliced `FixedSizeBinaryArray` itself.
        let array = array
            .execute::<FixedSizeBinaryArray>(&mut ctx)?
            .into_array();
        let dtype = array.dtype().clone();
        let len = array.len();

        let array_ctx = ArrayContext::empty();
        let serialized = array.serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;

        let mut concat = ByteBufferMut::empty();
        for buf in serialized {
            concat.extend_from_slice(buf.as_ref());
        }
        let parts = SerializedArray::try_from(concat.freeze())?;
        let decoded = parts.decode(&dtype, len, &ReadContext::new(array_ctx.to_ids()), &SESSION)?;

        assert_arrays_eq!(decoded, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn deserialize_ignores_trailing_children() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::FixedSizeBinary(2, Nullability::Nullable);
        let buffers = [aligned_values(b"abcdef", 2)];
        let expected = FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None, Some(b"ef")], 2);

        let decoded = deserialize(&dtype, 3, true, &buffers, &[validity(), validity()])?;
        assert_arrays_eq!(decoded, expected, &mut ctx);

        // Without a declared validity child, the first child is a trailing one.
        let expected =
            FixedSizeBinaryArray::from_option_iter([Some(b"ab"), Some(b"cd"), Some(b"ef")], 2);
        let decoded = deserialize(&dtype, 3, false, &buffers, &[validity()])?;
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::not_fixed_size_binary(
        DType::Binary(Nullability::Nullable),
        3,
        vec![values(b"abcdef")],
        vec![validity()],
        "requires a fixed-size binary dtype",
    )]
    #[case::no_buffer(
        DType::FixedSizeBinary(2, Nullability::Nullable),
        3,
        vec![],
        vec![validity()],
        "expects 1 buffer, got 0",
    )]
    #[case::short_buffer(
        DType::FixedSizeBinary(2, Nullability::Nullable),
        3,
        vec![values(b"abcd")],
        vec![validity()],
        "must contain 2 bytes per row",
    )]
    #[case::byte_count_overflow(
        DType::FixedSizeBinary(2, Nullability::Nullable),
        usize::MAX,
        vec![values(b"")],
        vec![validity()],
        "byte count must fit in usize",
    )]
    #[case::underaligned_buffer(
        DType::FixedSizeBinary(2, Nullability::Nullable),
        3,
        vec![values(b"abcdef")],
        vec![validity()],
        "must be aligned to 2 for byte width 2, got 1",
    )]
    #[case::validity_of_non_nullable(
        DType::FixedSizeBinary(2, Nullability::NonNullable),
        3,
        vec![aligned_values(b"abcdef", 2)],
        vec![validity()],
        "validity child requires a nullable dtype",
    )]
    #[case::missing_validity_child(
        DType::FixedSizeBinary(2, Nullability::Nullable),
        3,
        vec![aligned_values(b"abcdef", 2)],
        vec![],
        "expects at least 1 children, got 0",
    )]
    fn deserialize_rejects(
        #[case] dtype: DType,
        #[case] len: usize,
        #[case] buffers: Vec<BufferHandle>,
        #[case] children: Vec<ArrayRef>,
        #[case] expected_error: &str,
    ) {
        let error = deserialize(&dtype, len, true, &buffers, &children)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected_error), "{error}");
    }

    #[test]
    fn metadata_golden() {
        let metadata = FixedSizeBinaryMetadata { has_validity: true };
        check_metadata("fixed_size_binary.metadata", &metadata.encode_to_vec());
    }
}
