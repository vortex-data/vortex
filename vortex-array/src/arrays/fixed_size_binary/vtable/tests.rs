// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::future::BoxFuture;
use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::is_sorted::is_sorted;
use crate::aggregate_fn::fns::is_sorted::is_strict_sorted;
use crate::aggregate_fn::fns::min_max::MinMaxResult;
use crate::aggregate_fn::fns::min_max::min_max;
use crate::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::assert_arrays_eq;
use crate::buffer::BufferHandle;
use crate::buffer::DeviceBuffer;
use crate::builtins::ArrayBuiltins;
use crate::compute::conformance::filter::test_filter_conformance;
use crate::compute::conformance::mask::test_mask_conformance;
use crate::compute::conformance::take::test_take_conformance;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::patches::Patches;
use crate::scalar::Scalar;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn nullable_array() -> FixedSizeBinaryArray {
    FixedSizeBinaryArray::from_option_iter(
        [Some(b"aaa"), None, Some(b"ccc"), Some(b"ddd"), None],
        3,
    )
}

#[rstest]
#[case::wrong_buffer_length(
    FixedSizeBinaryArray::try_new(ByteBuffer::copy_from(b"abcd"), 2, Validity::NonNullable, 3),
    "FixedSizeBinary values must contain 2 bytes per row"
)]
#[case::misaligned_buffer_handle(
    FixedSizeBinaryArray::try_new_handle(
        BufferHandle::new_host(ByteBuffer::copy_from(b"abcdef").slice_unaligned(1..5)),
        2,
        Validity::NonNullable,
        2,
    ),
    "is not aligned to 2 for byte width 2"
)]
#[case::byte_count_overflow(
    FixedSizeBinaryArray::try_new(
        ByteBuffer::empty(),
        2,
        Validity::NonNullable,
        usize::MAX / 2 + 1,
    ),
    "fixed-size binary byte count must fit in usize",
)]
#[case::validity_of_another_length(
    FixedSizeBinaryArray::try_new(
        ByteBuffer::copy_from(b"abcd"),
        2,
        Validity::from_iter([true, false, true]),
        2,
    ),
    "FixedSizeBinary validity must contain one boolean per row",
)]
fn construction_rejects(
    #[case] result: VortexResult<FixedSizeBinaryArray>,
    #[case] expected_error: &str,
) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains(expected_error), "{error}");
}

#[rstest]
#[case::zero(0, Alignment::none())]
#[case::one(1, Alignment::none())]
#[case::two(2, Alignment::new(2))]
#[case::three(3, Alignment::none())]
#[case::sixteen(16, Alignment::new(16))]
#[case::default_cap(
    u32::try_from(Alignment::DEFAULT_ALIGNMENT.as_usize())
        .vortex_expect("default alignment fits in u32"),
    Alignment::DEFAULT_ALIGNMENT
)]
#[case::above_cap(
    u32::try_from(Alignment::DEFAULT_ALIGNMENT.as_usize() * 2)
        .vortex_expect("2x default alignment fits in u32"),
    Alignment::DEFAULT_ALIGNMENT
)]
#[case::max_power_of_two(1 << 31, Alignment::DEFAULT_ALIGNMENT)]
fn required_alignment_matches_width(#[case] byte_width: u32, #[case] expected: Alignment) {
    assert_eq!(
        FixedSizeBinaryArray::required_alignment(byte_width),
        expected
    );
}

#[test]
fn try_new_aligns_misaligned_host_buffer() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let misaligned = ByteBuffer::copy_from(b"abcdef").slice_unaligned(1..5);
    let array = FixedSizeBinaryArray::try_new(misaligned, 2, Validity::NonNullable, 2)?;
    assert!(array.buffer_handle().is_aligned_to(Alignment::new(2)));
    let expected = FixedSizeBinaryArray::from_iter([b"bc", b"de"], 2);
    assert_arrays_eq!(array, expected, &mut ctx);
    Ok(())
}

#[test]
fn with_buffers_rejects_underdeclared_alignment() -> VortexResult<()> {
    let alignment = Alignment::new(4);
    let values = ByteBuffer::copy_from_aligned(b"abcdefgh", alignment);
    let array =
        FixedSizeBinaryArray::try_new(values.clone(), 4, Validity::NonNullable, 2)?.into_array();
    let replacement = BufferHandle::new_host(values.aligned(Alignment::none()));

    // SAFETY: The replacement uses the same bytes and changes only the declared alignment.
    let result = unsafe { array.with_buffers([replacement]) };

    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("is not aligned to 4 for byte width 4, got 1"),
        "{error}"
    );

    Ok(())
}

#[test]
fn non_power_of_two_and_zero_accept_byte_alignment() -> VortexResult<()> {
    let non_pow2 = FixedSizeBinaryArray::try_new(
        ByteBuffer::copy_from(b"abcdef"),
        3,
        Validity::NonNullable,
        2,
    )?;
    assert_eq!(non_pow2.len(), 2);

    let zero_width =
        FixedSizeBinaryArray::try_new(ByteBuffer::empty(), 0, Validity::NonNullable, 3)?;
    assert_eq!(zero_width.len(), 3);
    Ok(())
}

#[test]
fn from_option_iter_preserves_alignment_across_growth() {
    let value = [0xCDu8; 256];
    // `filter` hides the lower bound (`size_hint().0 == 0`), forcing `ByteBufferMut` to grow.
    let array =
        FixedSizeBinaryArray::from_option_iter((0..8).filter(|_| true).map(|_| Some(value)), 256);
    assert_eq!(array.len(), 8);
}

#[test]
fn scalar_at() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = nullable_array().into_array();
    assert_eq!(
        array.execute_scalar(0, &mut ctx)?,
        Scalar::fixed_size_binary(b"aaa".to_vec(), Nullability::Nullable)
    );
    assert_eq!(
        array.execute_scalar(1, &mut ctx)?,
        Scalar::null(DType::FixedSizeBinary(3, Nullability::Nullable))
    );
    Ok(())
}

#[test]
fn slice() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let sliced = nullable_array().into_array().slice(1..4)?;
    let expected = FixedSizeBinaryArray::from_option_iter([None, Some(b"ccc"), Some(b"ddd")], 3);
    assert_arrays_eq!(sliced, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::value(
    Scalar::fixed_size_binary(b"ab".to_vec(), Nullability::NonNullable),
    FixedSizeBinaryArray::from_iter([b"ab"; 3], 2),
)]
#[case::nullable_value(
    Scalar::fixed_size_binary(b"ab".to_vec(), Nullability::Nullable),
    FixedSizeBinaryArray::from_option_iter([Some(b"ab"); 3], 2),
)]
#[case::null(
    Scalar::null(DType::FixedSizeBinary(2, Nullability::Nullable)),
    FixedSizeBinaryArray::from_option_iter([None::<&[u8]>; 3], 2),
)]
#[case::zero_width_value(
    Scalar::fixed_size_binary(ByteBuffer::empty(), Nullability::NonNullable),
    FixedSizeBinaryArray::from_iter([b""; 3], 0),
)]
#[case::zero_width_null(
    Scalar::null(DType::FixedSizeBinary(0, Nullability::Nullable)),
    FixedSizeBinaryArray::from_option_iter([None::<&[u8]>; 3], 0),
)]
fn constant_canonicalizes(
    #[case] scalar: Scalar,
    #[case] expected: FixedSizeBinaryArray,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = ConstantArray::new(scalar.clone(), 3)
        .into_array()
        .execute::<FixedSizeBinaryArray>(&mut ctx)?;
    assert_eq!(array.dtype(), scalar.dtype());
    assert!(
        array
            .buffer_handle()
            .is_aligned_to(FixedSizeBinaryArray::required_alignment(array.byte_width()))
    );
    assert_arrays_eq!(array, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::byte_count_overflow(2, usize::MAX / 2 + 1)]
#[case::allocation_size_overflow(1, isize::MAX as usize)]
fn constant_rejects_oversized_values(#[case] byte_width: u32, #[case] len: usize) {
    let mut ctx = SESSION.create_execution_ctx();
    let scalar = Scalar::null(DType::FixedSizeBinary(byte_width, Nullability::Nullable));
    let error = ConstantArray::new(scalar, len)
        .into_array()
        .execute::<FixedSizeBinaryArray>(&mut ctx)
        .unwrap_err();
    assert!(
        error.to_string().contains("too large to allocate"),
        "{error}"
    );
}

#[test]
fn patch() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let patches = Patches::new(
        5,
        10,
        buffer![11u32, 14].into_array(),
        FixedSizeBinaryArray::from_option_iter([Some(b"xyz"), None], 3).into_array(),
        None,
        &mut ctx,
    )?;
    let patched = nullable_array().patch(&patches, &mut ctx)?;
    let expected = FixedSizeBinaryArray::from_option_iter(
        [Some(b"aaa"), Some(b"xyz"), Some(b"ccc"), Some(b"ddd"), None],
        3,
    );
    assert_arrays_eq!(patched, expected, &mut ctx);
    Ok(())
}

#[test]
fn patch_rejects_row_outside_array() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let index = usize::MAX / 2 + 1;
    let patches = Patches::new(
        index + 1,
        0,
        buffer![index as u64].into_array(),
        FixedSizeBinaryArray::from_iter([b"cd"], 2).into_array(),
        None,
        &mut ctx,
    )?;
    let error = FixedSizeBinaryArray::from_iter([b"ab"], 2)
        .patch(&patches, &mut ctx)
        .unwrap_err();
    assert!(error.to_string().contains("is out of bounds"), "{error}");
    Ok(())
}

#[rstest]
#[case::non_nullable(FixedSizeBinaryArray::from_iter(
    [b"aaaa", b"bbbb", b"cccc", b"dddd", b"eeee"],
    4,
).into_array())]
#[case::nullable(nullable_array().into_array())]
#[case::width_3(FixedSizeBinaryArray::from_iter(
    (0u8..50).map(|i| [i, i.wrapping_mul(3), 7]),
    3,
).into_array())]
#[case::width_16(FixedSizeBinaryArray::from_option_iter(
    (0u8..40).map(|i| (i % 5 != 0).then_some([i; 16])),
    16,
).into_array())]
#[case::zero_width(FixedSizeBinaryArray::from_option_iter(
    [Some(b""), None, Some(b""), Some(b"")],
    0,
).into_array())]
#[case::empty(FixedSizeBinaryArray::from_iter(std::iter::empty::<[u8; 4]>(), 4).into_array())]
#[case::sliced(FixedSizeBinaryArray::from_option_iter(
    (0u8..20).map(|i| (i % 3 != 0).then_some([i; 5])),
    5,
).into_array().slice(3..17).vortex_expect("slice in bounds"))]
fn structural_conformance(#[case] array: ArrayRef) {
    let mut ctx = SESSION.create_execution_ctx();
    test_take_conformance(&array, &mut ctx);
    test_filter_conformance(&array, &mut ctx);
    test_mask_conformance(&array, &mut ctx);
}

#[test]
fn scalar_at_on_device() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(DeviceBytes {
        bytes: ByteBuffer::copy_from(b"abcdef"),
        fail_copy: false,
    }));
    let array = FixedSizeBinaryArray::try_new_handle(values, 3, Validity::NonNullable, 2)?;

    assert_eq!(
        array.into_array().execute_scalar(1, &mut ctx)?,
        Scalar::fixed_size_binary(ByteBuffer::copy_from(b"def"), Nullability::NonNullable),
    );
    Ok(())
}

#[vortex_hegel::test(test_cases = 16)]
fn test_fixed_size_binary_order_and_fill(tc: TestCase) {
    let byte_width = tc.draw(gs::sampled_from(&[0u32, 1, 3, 16]));
    let value = gs::vecs(gs::integers::<u8>())
        .min_size(byte_width as usize)
        .max_size(byte_width as usize);
    let mut rows = tc.draw(gs::vecs(gs::optional(value)).max_size(24));
    if tc.draw(gs::booleans()) {
        rows.sort_unstable();
    }

    let split = tc.draw(gs::integers::<usize>().max_value(rows.len()));
    check_fixed_size_binary_order_and_fill(byte_width, &rows, split)
        .vortex_expect("check fixed-size binary order and fill");
}

/// Compares dense and chunked ordering against the order of optional byte vectors.
fn check_fixed_size_binary_order_and_fill(
    byte_width: u32,
    rows: &[Option<Vec<u8>>],
    split: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let make_array = |rows: &[Option<Vec<u8>>]| {
        FixedSizeBinaryArray::from_option_iter(rows.iter().map(Option::as_deref), byte_width)
            .into_array()
    };
    let array = make_array(rows);
    let chunked = ChunkedArray::try_new(
        [make_array(&rows[..split]), make_array(&rows[split..])],
        array.dtype().clone(),
    )?
    .into_array();

    let make_scalar = |bytes: &[u8]| {
        Scalar::fixed_size_binary(ByteBuffer::copy_from(bytes), Nullability::NonNullable)
    };
    let expected_min_max = rows
        .iter()
        .flatten()
        .min()
        .zip(rows.iter().flatten().max())
        .map(|(min, max)| MinMaxResult {
            min: make_scalar(min),
            max: make_scalar(max),
        });
    let expected_sorted = rows.windows(2).all(|pair| pair[0] <= pair[1]);
    let expected_strictly_sorted = rows.windows(2).all(|pair| pair[0] < pair[1]);

    for input in [&array, &chunked] {
        assert_eq!(
            min_max(input, &mut ctx, NumericalAggregateOpts::default())?,
            expected_min_max
        );
        assert_eq!(is_sorted(input, &mut ctx)?, expected_sorted);
        assert_eq!(is_strict_sorted(input, &mut ctx)?, expected_strictly_sorted);
    }

    let fill = vec![0xfe; byte_width as usize];
    let expected = FixedSizeBinaryArray::from_iter(
        rows.iter().map(|value| value.as_deref().unwrap_or(&fill)),
        byte_width,
    );
    assert_arrays_eq!(chunked.fill_null(make_scalar(&fill))?, expected, &mut ctx);

    Ok(())
}

#[rstest]
#[case::empty_payload(0)]
#[case::aligned_payload(16)]
fn test_fixed_size_binary_uncompressed_size(#[case] width: u32) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let bytes = vec![0xff; width as usize];
    let payload_size = 3 * width as usize;
    let array = FixedSizeBinaryArray::from_option_iter([None, Some(&bytes), None], width);
    let constant = ConstantArray::new(
        Scalar::fixed_size_binary(bytes, Nullability::NonNullable),
        3,
    )
    .into_array();

    // The nullable array uses one packed byte for validity; the constant has no validity buffer.
    assert_eq!(
        uncompressed_size_in_bytes(&array.into_array(), &mut ctx)?,
        payload_size + 1,
    );
    assert_eq!(
        uncompressed_size_in_bytes(&constant, &mut ctx)?,
        payload_size,
    );

    Ok(())
}

#[test]
fn test_fixed_size_binary_sorted_on_device() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(DeviceBytes {
        bytes: ByteBuffer::copy_from(b"abcdef"),
        fail_copy: false,
    }));
    let array = FixedSizeBinaryArray::try_new_handle(values, 3, Validity::NonNullable, 2)?;

    assert!(is_strict_sorted(&array.into_array(), &mut ctx)?);

    Ok(())
}

#[test]
fn test_fixed_size_binary_device_copy_errors() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(DeviceBytes {
        bytes: ByteBuffer::copy_from(b"abcdef"),
        fail_copy: true,
    }));
    let array =
        FixedSizeBinaryArray::try_new_handle(values, 3, Validity::from_iter([true, false]), 2)?
            .into_array();
    let fill = Scalar::fixed_size_binary(ByteBuffer::copy_from(b"ghi"), Nullability::NonNullable);

    let extrema_error = min_max(&array, &mut ctx, NumericalAggregateOpts::default()).unwrap_err();
    let fill_error = array
        .fill_null(fill)?
        .execute::<FixedSizeBinaryArray>(&mut ctx)
        .unwrap_err();

    assert!(extrema_error.to_string().contains("device copy failed"));
    assert!(fill_error.to_string().contains("device copy failed"));
    Ok(())
}

#[test]
fn test_fixed_size_binary_all_null_sorted_without_device_copy() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(DeviceBytes {
        bytes: ByteBuffer::copy_from(b"abcdef"),
        fail_copy: true,
    }));
    let array =
        FixedSizeBinaryArray::try_new_handle(values, 3, Validity::AllInvalid, 2)?.into_array();

    assert!(is_sorted(&array, &mut ctx)?);
    assert!(!is_strict_sorted(&array, &mut ctx)?);
    Ok(())
}

#[test]
fn test_fill_null_zero_width_keeps_device_buffer() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BufferHandle::new_device(Arc::new(DeviceBytes {
        bytes: ByteBuffer::empty(),
        fail_copy: true,
    }));
    let array =
        FixedSizeBinaryArray::try_new_handle(values, 0, Validity::from_iter([true, false]), 2)?;
    let fill = Scalar::fixed_size_binary(ByteBuffer::empty(), Nullability::NonNullable);

    let filled = array
        .into_array()
        .fill_null(fill)?
        .execute::<FixedSizeBinaryArray>(&mut ctx)?;

    assert!(!filled.buffer_handle().is_on_host());
    assert_eq!(filled.len(), 2);
    assert!(matches!(filled.validity()?, Validity::NonNullable));
    Ok(())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct DeviceBytes {
    bytes: ByteBuffer,
    fail_copy: bool,
}

impl DeviceBuffer for DeviceBytes {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn alignment(&self) -> Alignment {
        self.bytes.alignment()
    }

    fn copy_to_host_sync(&self, alignment: Alignment) -> VortexResult<ByteBuffer> {
        if self.fail_copy {
            vortex_bail!("device copy failed");
        }
        Ok(self.bytes.clone().aligned(alignment))
    }

    fn copy_to_host(
        &self,
        alignment: Alignment,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ByteBuffer>>> {
        let bytes = self.copy_to_host_sync(alignment)?;
        Ok(Box::pin(async { Ok(bytes) }))
    }

    fn slice(&self, range: Range<usize>) -> Arc<dyn DeviceBuffer> {
        Arc::new(Self {
            bytes: self.bytes.slice(range),
            fail_copy: self.fail_copy,
        })
    }

    fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
        Ok(Arc::new(Self {
            bytes: self.bytes.clone().aligned(alignment),
            fail_copy: self.fail_copy,
        }))
    }
}
