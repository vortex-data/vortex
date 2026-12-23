// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_session::VortexSession;

use crate::arrays::Decimal;
use crate::arrays::Masked;
use crate::arrays::Slice;
use crate::arrays::fixed_width::FixedWidthMaskedValidityRule;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNullReduce;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Masked, Decimal, const { &FixedWidthMaskedValidityRule });
    kernels.register_reduce_parent_rule(Cast, Decimal, const { &CastReduceAdaptor(Decimal) });
    kernels.register_reduce_parent_rule(
        AssertNotNull,
        Decimal,
        const { &AssertNotNullReduce(Decimal) },
    );
    kernels.register_reduce_parent_rule(MaskFn, Decimal, const { &MaskReduceAdaptor(Decimal) });
    kernels.register_reduce_parent_rule(Slice, Decimal, const { &SliceReduceAdaptor(Decimal) });
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use futures::future::BoxFuture;
    use num_traits::AsPrimitive;
    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::Decimal;
    use crate::arrays::DecimalArray;
    use crate::arrays::MaskedArray;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::buffer::DeviceBuffer;
    use crate::dtype::DecimalDType;
    use crate::match_each_decimal_value_type;
    use crate::optimizer::ArrayOptimizer;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    // Host-backed storage exposes device slicing without allowing implicit host copies.
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct TestDeviceBuffer(ByteBuffer);

    impl DeviceBuffer for TestDeviceBuffer {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn len(&self) -> usize {
            self.0.len()
        }

        fn alignment(&self) -> Alignment {
            self.0.alignment()
        }

        fn copy_to_host_sync(&self, _alignment: Alignment) -> VortexResult<ByteBuffer> {
            vortex_bail!("decimal slicing must not copy device values to the host")
        }

        fn copy_to_host(
            &self,
            _alignment: Alignment,
        ) -> VortexResult<BoxFuture<'static, VortexResult<ByteBuffer>>> {
            vortex_bail!("decimal slicing must not copy device values to the host")
        }

        fn slice(&self, range: Range<usize>) -> Arc<dyn DeviceBuffer> {
            Arc::new(Self(self.0.slice(range)))
        }

        fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
            assert!(self.alignment().is_aligned_to(alignment));
            Ok(self)
        }
    }

    // Exercise composed byte offsets at every storage width without allowing a host copy.
    #[rstest]
    fn test_slice_buffer_handle(#[values(2, 4, 9, 18, 38, 76)] precision: u8) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(precision, 1);
        let values_type = dtype.canonical_values_type();
        let bytes = match_each_decimal_value_type!(values_type, |D| {
            Buffer::<D>::from_iter([-12i8, 34, -56, 78, 90, 12].map(|value| value.as_()))
                .into_byte_buffer()
        });
        let handle = BufferHandle::new_device(Arc::new(TestDeviceBuffer(bytes.clone())));
        let validity = Validity::from_iter([true, false, true, false, true, true]);
        let array =
            DecimalArray::try_new_handle(handle, values_type, dtype, validity.clone(), &mut ctx)?
                .into_array();
        let sliced = array.slice(1..5)?;

        let range = 1..3;
        let nested = sliced.slice(range.clone())?.optimize_ctx(&SESSION)?;
        let decimal = nested.as_::<Decimal>();
        let byte_width = values_type.byte_width();
        let original_range = range.start + 1..range.end + 1;
        let expected_bytes =
            bytes.slice(original_range.start * byte_width..original_range.end * byte_width);
        let handle = decimal.buffer_handle();

        assert_eq!(nested.len(), range.len());
        assert_eq!(nested.dtype(), array.dtype());
        assert_eq!(decimal.values_type(), values_type);
        assert_eq!(handle.len(), range.len() * byte_width);
        assert!(handle.is_on_device());
        assert!(handle.is_aligned_to(bytes.alignment()));

        let actual_bytes = &handle
            .as_device()
            .as_any()
            .downcast_ref::<TestDeviceBuffer>()
            .ok_or_else(|| vortex_err!("expected TestDeviceBuffer"))?
            .0;
        assert_eq!(actual_bytes, &expected_bytes);
        assert_eq!(actual_bytes.as_ptr(), expected_bytes.as_ptr());
        assert_arrays_eq!(
            decimal.validity()?.to_array(nested.len()),
            validity.to_array(array.len()).slice(original_range)?,
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn test_masked_pushdown_preserves_device_buffer() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(5, 1);
        let values_type = dtype.canonical_values_type();
        let bytes = Buffer::<i32>::from_iter([10, 20, 30, 40]).into_byte_buffer();
        let handle = BufferHandle::new_device(Arc::new(TestDeviceBuffer(bytes)));
        let array = DecimalArray::try_new_handle(
            handle,
            values_type,
            dtype,
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let mask = Validity::from_iter([true, false, true, false]);
        let masked = MaskedArray::try_new(array, mask.clone(), &mut ctx)?.into_array();
        let reduced = masked.optimize_ctx(&SESSION)?;
        let decimal = reduced.as_::<Decimal>();

        assert!(decimal.buffer_handle().is_on_device());
        assert_arrays_eq!(
            decimal.validity()?.to_array(reduced.len()),
            mask.to_array(4),
            &mut ctx
        );

        Ok(())
    }
}
