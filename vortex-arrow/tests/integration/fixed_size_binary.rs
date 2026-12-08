// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Test plain fixed-size binary values at the Arrow conversion boundary.
//!
//! Arrow's signed width and its explicit row count for zero-width values are part of the contract.

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::FixedSizeBinaryArray as ArrowFixedSizeBinaryArray;
use arrow_array::cast::AsArray;
use arrow_buffer::Buffer as ArrowBuffer;
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use arrow_schema::Field;
use futures::future::BoxFuture;
use rstest::rstest;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::FixedSizeBinary;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::buffer::DeviceBuffer;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::ToArrowDatum;
use vortex_arrow::convert::from_arrow_dyn;
use vortex_arrow::from_arrow_datum;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

#[derive(Debug, PartialEq, Eq, Hash)]
struct UnreadableDeviceBuffer(usize);

impl DeviceBuffer for UnreadableDeviceBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn len(&self) -> usize {
        self.0
    }

    fn alignment(&self) -> Alignment {
        Alignment::none()
    }

    fn copy_to_host_sync(&self, _alignment: Alignment) -> VortexResult<ByteBuffer> {
        vortex_bail!("device buffer transfer failed")
    }

    fn copy_to_host(
        &self,
        alignment: Alignment,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ByteBuffer>>> {
        let result = self.copy_to_host_sync(alignment);
        Ok(Box::pin(async move { result }))
    }

    fn slice(&self, range: Range<usize>) -> Arc<dyn DeviceBuffer> {
        Arc::new(Self(range.len()))
    }

    fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
        if !self.is_aligned(alignment) {
            vortex_bail!("cannot realign unreadable device buffer");
        }

        Ok(self)
    }
}

#[rstest]
#[case::zero_width(0)]
#[case::odd_width(3)]
#[case::same_width_as_uuid(16)]
#[case::maximum_arrow_width(i32::MAX)]
fn test_fixed_size_binary_dtype_round_trip(#[case] width: i32) -> VortexResult<()> {
    let session = VortexSession::empty();
    let dtype = DType::FixedSizeBinary(u32::try_from(width)?, Nullability::Nullable);
    let field = session.arrow().to_arrow_field("bytes", &dtype)?;

    assert_eq!(field.data_type(), &DataType::FixedSizeBinary(width));
    assert!(field.extension_type_name().is_none());
    assert_eq!(session.arrow().from_arrow_field(&field)?, dtype);

    Ok(())
}

#[test]
fn test_fixed_size_binary_rejects_unrepresentable_widths() -> VortexResult<()> {
    let session = VortexSession::empty();
    let negative = DataType::FixedSizeBinary(-1);
    assert!(
        session
            .arrow()
            .from_arrow_datatype(&negative, Nullability::Nullable)
            .is_err()
    );

    let width = i32::MAX as u32 + 1;
    let dtype = DType::FixedSizeBinary(width, Nullability::Nullable);
    assert!(session.arrow().to_arrow_datatype(&dtype).is_err());
    assert!(Scalar::null(dtype).to_arrow_datum().is_err());

    let empty = FixedSizeBinaryArray::try_new(ByteBuffer::empty(), width, Validity::AllValid, 0)?;
    assert!(
        empty
            .execute_arrow(None, &mut session.create_execution_ctx())
            .is_err()
    );
    Ok(())
}

#[test]
fn test_fixed_size_binary_import_sliced_misaligned_values() -> VortexResult<()> {
    let bytes = ArrowBuffer::from_slice_ref(b"XaaaaBBBBccccY").slice(1);
    let arrow = ArrowFixedSizeBinaryArray::try_new(
        4,
        bytes,
        Some(NullBuffer::from(vec![true, false, true])),
    )?;
    let arrow = arrow.slice(1, 2);
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();

    let imported = from_arrow_dyn(&arrow, true)?;
    let expected = FixedSizeBinaryArray::from_option_iter([None, Some(b"cccc")], 4);
    assert_arrays_eq!(imported, expected, ctx);
    let exported = imported.execute_arrow(None, ctx)?;
    assert_eq!(exported.as_fixed_size_binary(), &arrow);

    let imported = from_arrow_dyn(&arrow, false)?;
    let expected = FixedSizeBinaryArray::from_iter([b"\0\0\0\0", b"cccc"], 4);
    assert_arrays_eq!(imported, expected, ctx);

    Ok(())
}

#[test]
fn test_fixed_size_binary_aligned_values_share_storage() -> VortexResult<()> {
    let bytes = ArrowBuffer::from_slice_ref(b"abcd!");
    let arrow = ArrowFixedSizeBinaryArray::try_new(4, bytes, None)?;
    let imported = from_arrow_dyn(&arrow, false)?;
    let values = imported.as_::<FixedSizeBinary>().values();
    assert_eq!(values.as_ptr(), arrow.values().as_ptr());
    assert_eq!(values.as_slice(), b"abcd");

    let mut ctx = VortexSession::empty().create_execution_ctx();
    let exported = imported.execute_arrow(None, &mut ctx)?;
    assert_eq!(
        exported.as_fixed_size_binary().values().as_ptr(),
        values.as_ptr()
    );

    Ok(())
}

#[test]
fn test_fixed_size_binary_export_propagates_device_transfer_error() -> VortexResult<()> {
    let ctx = &mut VortexSession::empty().create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(UnreadableDeviceBuffer(3)));
    let array = FixedSizeBinaryArray::try_new_handle(values, 3, Validity::NonNullable, 1)?;

    let error = array
        .execute_arrow(None, ctx)
        .expect_err("exporting device values requires a successful host transfer");
    assert!(error.to_string().contains("device buffer transfer failed"));

    Ok(())
}

#[rstest]
#[case::all_valid(None)]
#[case::partially_valid(Some(NullBuffer::from(vec![false, true, false])))]
fn test_fixed_size_binary_zero_width_round_trip(
    #[case] nulls: Option<NullBuffer>,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();
    let arrow = Arc::new(ArrowFixedSizeBinaryArray::try_new_with_len(
        0,
        ArrowBuffer::default(),
        nulls,
        3,
    )?);

    let arrow_ref = Arc::clone(&arrow);
    let imported = session.arrow().from_arrow_array(arrow_ref, true)?;
    let exported = imported.execute_arrow(None, ctx)?;
    let exported = exported.as_fixed_size_binary();

    assert_eq!(exported, arrow.as_ref());
    assert_eq!(exported.len(), 3);
    assert!(exported.values().is_empty());

    Ok(())
}

#[test]
fn test_fixed_size_binary_nested_chunked_round_trip() -> VortexResult<()> {
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();
    let first = FixedSizeBinaryArray::from_option_iter([Some([0xff; 16]), None], 16);
    let second = FixedSizeBinaryArray::from_option_iter([Some([0x80; 16])], 16);
    let dtype = first.dtype().clone();
    let chunked = ChunkedArray::try_new(vec![first.into_array(), second.into_array()], dtype)?;
    let nested = StructArray::from_fields(&[("value", chunked.into_array())])?.into_array();
    let field = session.arrow().to_arrow_field("root", nested.dtype())?;

    let arrow = nested.clone().execute_arrow(Some(&field), ctx)?;
    let child = arrow.as_struct().column(0).as_fixed_size_binary();
    assert_eq!(child.value_length(), 16);
    assert!(child.is_null(1));
    let imported = session.arrow().from_arrow_array(arrow, &field)?;
    assert_arrays_eq!(imported, nested, ctx);

    Ok(())
}

#[test]
fn test_fixed_size_binary_rejects_different_target_width() {
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();
    let array = FixedSizeBinaryArray::from_iter([b"abc"], 3);
    let field = Field::new("value", DataType::FixedSizeBinary(4), false);
    let err = array
        .execute_arrow(Some(&field), ctx)
        .expect_err("an explicit target cannot change the byte width");
    assert!(err.to_string().contains("byte widths must match"));
}

#[rstest]
#[case::zero_width(0)]
#[case::odd_width(3)]
#[case::same_width_as_uuid(16)]
fn test_fixed_size_binary_scalar_round_trip(#[case] width: u32) -> VortexResult<()> {
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();
    let dtype = DType::FixedSizeBinary(width, Nullability::Nullable);
    let value = Scalar::fixed_size_binary(
        ByteBuffer::copy_from(vec![0xff; usize::try_from(width)?]),
        Nullability::Nullable,
    );

    for scalar in [value, Scalar::null(dtype)] {
        let datum = scalar.to_arrow_datum()?;
        let (arrow, is_scalar) = datum.get();

        assert!(is_scalar);
        assert_eq!(arrow.len(), 1);
        assert_eq!(
            arrow.data_type(),
            &DataType::FixedSizeBinary(i32::try_from(width)?)
        );
        assert_eq!(arrow.is_null(0), scalar.is_null());
        assert_eq!(from_arrow_datum(datum.as_ref(), true, ctx)?, scalar);
    }

    Ok(())
}

#[test]
fn test_from_arrow_datum_rejects_an_array_not_marked_scalar() -> VortexResult<()> {
    let session = VortexSession::empty();
    let ctx = &mut session.create_execution_ctx();
    let array = ArrowFixedSizeBinaryArray::try_new(3, ArrowBuffer::from_slice_ref(b"abc"), None)?;

    assert!(from_arrow_datum(&array, false, ctx).is_err());

    Ok(())
}

#[cfg(feature = "_test-harness-hegel")]
mod property_tests {
    use std::sync::Arc;

    use arrow_array::FixedSizeBinaryArray as ArrowFixedSizeBinaryArray;
    use arrow_array::cast::AsArray;
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::VortexSessionExecute;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    fn round_trip(tc: &TestCase) -> VortexResult<()> {
        let width = tc.draw(gs::integers::<usize>().min_value(0).max_value(32));
        let bytes = gs::vecs(gs::integers::<u8>())
            .min_size(width)
            .max_size(width);
        let rows = tc.draw(gs::vecs(gs::optional(bytes)).max_size(32));
        let arrow = Arc::new(ArrowFixedSizeBinaryArray::try_from_sparse_iter_with_size(
            rows.into_iter(),
            i32::try_from(width)?,
        )?);

        let session = VortexSession::empty();
        let ctx = &mut session.create_execution_ctx();
        let arrow_ref = Arc::clone(&arrow);
        let imported = session.arrow().from_arrow_array(arrow_ref, true)?;
        let exported = imported.execute_arrow(None, ctx)?;
        assert_eq!(exported.as_fixed_size_binary(), arrow.as_ref());

        Ok(())
    }

    #[vortex_hegel::test(test_cases = 12)]
    fn test_fixed_size_binary_array_round_trip(tc: TestCase) {
        round_trip(&tc).expect("Arrow round trip should preserve fixed-size binary rows");
    }
}
