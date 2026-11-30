// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests for construction and validation of the global bit width and block offsets.

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::Array;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::PrimitiveBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use crate::BitPacked;
use crate::BitPackedArray;
use crate::BitPackedArrayExt;
use crate::BitPackedArraySlotsExt;
use crate::BitPackedData;
use crate::BitWidths;
use crate::BitWidthsView;
use crate::FoR;
use crate::bitpacking::bitpack_compress::bitpack_to_best_bit_width;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn encode(values: &[u32]) -> VortexResult<BitPackedArray> {
    let mut ctx = SESSION.create_execution_ctx();
    bitpack_to_best_bit_width(&PrimitiveArray::from_iter(values.iter().copied()), &mut ctx)
}

fn uniform() -> VortexResult<BitPackedArray> {
    encode(&(0..3000u32).map(|i| i % 128).collect::<Vec<_>>())
}

fn with_block_offsets(array: &BitPackedArray, offsets: ArrayRef) -> VortexResult<BitPackedArray> {
    BitPacked::try_new_with_block_offsets(
        array.packed().clone(),
        array.dtype().as_ptype(),
        array.validity()?,
        array.patches(),
        offsets,
        array.len(),
        array.offset(),
    )
}

#[test]
fn global_bit_width_has_no_block_offsets() -> VortexResult<()> {
    let uniform = uniform()?;
    assert!(matches!(uniform.bit_widths(), BitWidthsView::Global(7)));
    assert!(uniform.block_offsets().is_none());
    Ok(())
}

#[rstest]
#[case::both(true, true)]
#[case::neither(false, false)]
fn global_bit_width_and_block_offsets_are_exclusive(
    #[case] constant: bool,
    #[case] offsets: bool,
) -> VortexResult<()> {
    let packed = BufferHandle::new_host(ByteBuffer::zeroed(128));
    let data = if constant {
        BitPackedData::try_new(packed, None, 1, 0)?
    } else {
        BitPackedData::try_new_blocked(packed, None, 0)?
    };
    let block_offsets = offsets.then(|| buffer![0u64, 128].into_array());
    let slots: ArraySlots = [None, None, None, None, block_offsets]
        .into_iter()
        .collect();
    let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
    assert!(
        Array::<BitPacked>::try_from_parts(ArrayParts::new(BitPacked, dtype, 1024, data, slots))
            .is_err()
    );
    Ok(())
}

#[rstest]
fn unsigned_block_offsets_are_supported(
    #[values(PType::U8, PType::U16, PType::U32, PType::U64)] ptype: PType,
) -> VortexResult<()> {
    let offsets = match_each_unsigned_integer_ptype!(ptype, |T| {
        PrimitiveArray::from_iter([127 as T, 255 as T]).into_array()
    });
    let array = BitPacked::try_new_with_block_offsets(
        BufferHandle::new_host(ByteBuffer::zeroed(128)),
        PType::U32,
        Validity::NonNullable,
        None,
        offsets.clone(),
        1024,
        0,
    )?;
    assert!(
        array
            .block_offsets()
            .is_some_and(|block_offsets| ArrayRef::ptr_eq(&offsets, block_offsets))
    );
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_iter([0u32; 1024]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[cfg(debug_assertions)]
#[test]
fn invalid_block_offsets_panic_in_debug() {
    for boundaries in [[0u8, 127], [128, 0], [0, 0]] {
        for ptype in [PType::U8, PType::U16, PType::U32, PType::U64] {
            let result = std::panic::catch_unwind(|| {
                let offsets = match_each_unsigned_integer_ptype!(ptype, |T| {
                    PrimitiveArray::from_iter(boundaries.map(T::from)).into_array()
                });
                BitPacked::try_new_with_block_offsets(
                    BufferHandle::new_host(ByteBuffer::zeroed(128)),
                    PType::U32,
                    Validity::NonNullable,
                    None,
                    offsets,
                    1024,
                    0,
                )
                .unwrap();
            });
            assert!(result.is_err(), "expected panic for {boundaries:?} {ptype}");
        }
    }

    for offsets in [
        buffer![0u64, 896, 1791, 2688],
        buffer![0u64, 896, 768, 2688],
        buffer![0u64, 768, 1536, 2304],
    ] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_block_offsets(&uniform().unwrap(), offsets.into_array()).unwrap();
        }));
        assert!(
            result.is_err(),
            "expected debug panic for invalid block boundaries"
        );
    }

    for ptype in [
        PType::U8,
        PType::I8,
        PType::U16,
        PType::I16,
        PType::U32,
        PType::I32,
        PType::U64,
        PType::I64,
    ] {
        let result = std::panic::catch_unwind(|| {
            let bit_width = u8::try_from(ptype.bit_width()).unwrap() + 1;
            single_block(ptype, bit_width, true).unwrap();
        });
        assert!(result.is_err(), "expected panic for too-wide block {ptype}");
    }
}

#[test]
fn block_offsets_validation_and_casts() -> VortexResult<()> {
    let base = uniform()?;
    let mut ctx = SESSION.create_execution_ctx();
    for offsets in [
        buffer![0u64, 896, 1792, 2688],
        buffer![0u64, 384, 1408, 2688],
    ] {
        let array = with_block_offsets(&base, offsets.into_array())?;
        assert!(matches!(array.bit_widths(), BitWidthsView::Blocked(_)));
        for dtype in [
            DType::Primitive(PType::U32, Nullability::Nullable),
            DType::Primitive(PType::U64, Nullability::NonNullable),
        ] {
            assert!(<BitPacked as CastReduce>::cast(array.as_view(), &dtype)?.is_none());
            assert!(<BitPacked as CastKernel>::cast(array.as_view(), &dtype, &mut ctx)?.is_none());
        }
    }

    let blocked = with_block_offsets(&base, buffer![128u64, 1024, 1920, 2816].into_array())?;
    assert_arrays_eq!(blocked, &base, &mut ctx);

    for invalid in [
        buffer![0u64, 896, 1792].into_array(),
        buffer![0i32, 896, 1792, 2688].into_array(),
        buffer![0f32, 896.0, 1792.0, 2688.0].into_array(),
        PrimitiveArray::from_option_iter([Some(0u32), Some(896), Some(1792), Some(2688)])
            .into_array(),
    ] {
        assert!(with_block_offsets(&base, invalid).is_err());
    }
    Ok(())
}

/// One block of `ptype` values packed at `bit_width`, either globally or through block offsets.
fn single_block(ptype: PType, bit_width: u8, block_offsets: bool) -> VortexResult<BitPackedArray> {
    let packed = BufferHandle::new_host(ByteBuffer::zeroed(128 * usize::from(bit_width)));
    if block_offsets {
        let end = 128 * u64::from(bit_width);
        BitPacked::try_new_with_block_offsets(
            packed,
            ptype,
            Validity::NonNullable,
            None,
            buffer![0u64, end].into_array(),
            1024,
            0,
        )
    } else {
        BitPacked::try_new(
            packed,
            ptype,
            Validity::NonNullable,
            None,
            bit_width,
            1024,
            0,
        )
    }
}

#[test]
fn bit_width_must_fit_ptype() -> VortexResult<()> {
    for ptype in [
        PType::U8,
        PType::I8,
        PType::U16,
        PType::I16,
        PType::U32,
        PType::I32,
        PType::U64,
        PType::I64,
    ] {
        let native = u8::try_from(ptype.bit_width())?;
        assert!(single_block(ptype, native, false).is_ok());
        assert!(single_block(ptype, native + 1, false).is_err());
        single_block(ptype, native, true)?;
    }
    Ok(())
}

#[test]
fn invalid_encoded_offsets_leave_builder_unchanged() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [
        (buffer![0u64, 384, 1023], 1024usize, "supported bit width"),
        (buffer![0u64, 640, 128], 1024, "decreasing"),
        (buffer![0u64, 512, 896], 1024, "span"),
        (buffer![0u64, 4224, 4352], 4352, "supported bit width"),
    ];
    for (offsets, packed_len, error) in cases {
        let array = BitPacked::try_new_with_block_offsets(
            BufferHandle::new_host(ByteBuffer::zeroed(packed_len)),
            PType::U32,
            Validity::AllValid,
            None,
            FoR::try_new(offsets.into_array(), 0u64.into())?.into_array(),
            2048,
            0,
        )?;
        let mut builder = PrimitiveBuilder::<u32>::with_capacity_in(
            Nullability::Nullable,
            array.len() + 2,
            ctx.allocator(),
        );
        builder.append_null();
        let err = array
            .append_to_builder(&mut builder, &mut ctx)
            .unwrap_err()
            .to_string();
        assert!(err.contains(error), "{err}");
        builder.append_value(7);
        assert_arrays_eq!(
            builder.finish_into_primitive(),
            PrimitiveArray::from_option_iter([None, Some(7u32)]),
            &mut ctx
        );
    }
    Ok(())
}

#[test]
fn construct_blocks_without_a_uniform_width() -> VortexResult<()> {
    // Two blocks at widths 3 and 4 occupy 896 bytes, which no constant width can represent.
    let array = BitPacked::try_new_with_block_offsets(
        BufferHandle::new_host(ByteBuffer::zeroed(896)),
        PType::U32,
        Validity::NonNullable,
        None,
        buffer![0u64, 384, 896].into_array(),
        2048,
        0,
    )?;
    assert!(matches!(array.bit_widths(), BitWidthsView::Blocked(_)));
    Ok(())
}

#[test]
fn empty_and_zero_width_arrays() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    assert!(matches!(
        encode(&[])?.bit_widths(),
        BitWidthsView::Global(0)
    ));
    let zeros = encode(&vec![0u32; 2049])?;
    assert!(matches!(zeros.bit_widths(), BitWidthsView::Global(0)));
    assert_eq!(zeros.packed().len(), 0);
    assert_arrays_eq!(zeros, PrimitiveArray::from_iter(vec![0u32; 2049]), &mut ctx);
    Ok(())
}

#[test]
fn into_parts_preserves_global_and_blocked_widths() -> VortexResult<()> {
    let parts = BitPacked::into_parts(uniform()?);
    assert!(matches!(parts.bit_widths, BitWidths::Global(7)));

    for offsets in [
        buffer![128u64, 640, 1152].into_array(),
        buffer![128u64, 512, 1152].into_array(),
    ] {
        let array = BitPacked::try_new_with_block_offsets(
            BufferHandle::new_host(ByteBuffer::zeroed(1024)),
            PType::U32,
            Validity::NonNullable,
            None,
            offsets.clone(),
            1500,
            17,
        )?;
        let parts = BitPacked::into_parts(array);
        let BitWidths::Blocked(block_offsets) = parts.bit_widths else {
            vortex_bail!("expected block offsets");
        };
        assert!(ArrayRef::ptr_eq(&offsets, &block_offsets));
        let rebuilt = BitPacked::try_new_with_block_offsets(
            parts.packed,
            PType::U32,
            parts.validity,
            parts.patches,
            block_offsets,
            parts.len,
            parts.offset,
        )?;
        assert_eq!(rebuilt.len(), 1500);
        assert_eq!(rebuilt.offset(), 17);
    }
    Ok(())
}

#[test]
fn test_all_null_slice_keeps_all_invalid_validity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let bitpacked = BitPacked::try_new(
        BufferHandle::new_host(ByteBuffer::zeroed(1024)),
        PType::U32,
        Validity::AllInvalid,
        None,
        8,
        1024,
        0,
    )?;
    let decoded = bitpacked
        .slice(10..20)?
        .execute::<PrimitiveArray>(&mut ctx)?;
    assert!(matches!(decoded.validity()?, Validity::AllInvalid));
    Ok(())
}
