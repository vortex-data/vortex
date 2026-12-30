// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use prost::Message as _;
use rstest::rstest;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::i256;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::test_harness::assert_decode_rejects_non_nullable;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BitSplit;
use crate::BitSplitArraySlotsExt;
use crate::BitSplitMetadata;
use crate::bit_split_id;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn deserialize(
    dtype: &DType,
    len: usize,
    metadata: &BitSplitMetadata,
    children: &[ArrayRef],
) -> VortexResult<ArrayRef> {
    ArrayPlugin::deserialize(
        &BitSplit,
        ArrayDeserialization::new(
            bit_split_id(),
            dtype,
            len,
            &metadata.encode_to_vec(),
            &[],
            &children,
        ),
        &SESSION,
    )
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_bit_split_metadata_golden() {
    check_metadata(
        "bitsplit.metadata",
        &BitSplitMetadata {
            rotate_left: 1,
            part_bit_widths: vec![8, 8],
            first_part_ptype: None,
        }
        .encode_to_vec(),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_bit_split_decimal_metadata_golden() {
    check_metadata(
        "bitsplit_decimal.metadata",
        &BitSplitMetadata {
            rotate_left: 0,
            part_bit_widths: vec![64, 64, 64],
            first_part_ptype: Some(PType::I16 as i32),
        }
        .encode_to_vec(),
    );
}

#[test]
fn test_plugin_roundtrip_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = PrimitiveArray::from_option_iter([
        Some(1.25f32),
        None,
        Some(-0.0),
        Some(42.5),
        Some(f32::INFINITY),
        Some(-1e-20),
    ]);
    let split = BitSplit::split(&input, 1, [8, 8, 16], &mut ctx)?;
    let sliced = split.into_array().slice(1..5)?.optimize_ctx(&SESSION)?;
    assert!(sliced.is::<BitSplit>());

    let serialized =
        ArrayPlugin::serialize(&BitSplit, &sliced, &SESSION)?.expect("BitSplit must serialize");
    assert_eq!(serialized.serialized_id, bit_split_id());
    assert!(serialized.buffers.is_empty());
    assert_eq!(serialized.children.len(), 3);

    let decoded = ArrayPlugin::deserialize(
        &BitSplit,
        ArrayDeserialization::new(
            serialized.serialized_id,
            sliced.dtype(),
            sliced.len(),
            &serialized.metadata,
            &[],
            &serialized.children,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(decoded, input.into_array().slice(1..5)?, &mut ctx);
    Ok(())
}

#[test]
fn test_deserialize_ignores_trailing_extra_child() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::Primitive(PType::U16, Nullability::NonNullable);
    let metadata = BitSplitMetadata {
        rotate_left: 1,
        part_bit_widths: vec![8, 8],
        first_part_ptype: None,
    };
    let children = vec![
        buffer![0xABu8, 0x00].into_array(),
        buffer![0xCDu8, 0x01].into_array(),
        buffer![99u64, 100].into_array(), // trailing additive extension child
    ];

    let decoded = deserialize(&dtype, 2, &metadata, &children)?;
    let expected_0 = ((0xABu16 << 8) | 0xCDu16).rotate_right(1);
    let expected_1 = 0x0001u16.rotate_right(1);
    assert_arrays_eq!(
        decoded,
        buffer![expected_0, expected_1].into_array(),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_deserialize_ignores_extra_node_buffer() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::Primitive(PType::U16, Nullability::NonNullable);
    let metadata = BitSplitMetadata {
        rotate_left: 0,
        part_bit_widths: vec![8, 8],
        first_part_ptype: None,
    };
    let children = vec![
        buffer![0x12u8, 0x34].into_array(),
        buffer![0x56u8, 0x78].into_array(),
    ];
    let extra_buffers = [BufferHandle::new_host(ByteBuffer::from(vec![1u8, 2, 3, 4]))];

    let decoded = ArrayPlugin::deserialize(
        &BitSplit,
        ArrayDeserialization::new(
            bit_split_id(),
            &dtype,
            2,
            &metadata.encode_to_vec(),
            &extra_buffers,
            &children,
        ),
        &SESSION,
    )?;
    assert_arrays_eq!(decoded, buffer![0x1256u16, 0x3478].into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_plugin_empty_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let empty = PrimitiveArray::empty::<f32>(Nullability::Nullable);
    let split = BitSplit::split_float_exponent(&empty, &mut ctx)?.into_array();

    let serialized =
        ArrayPlugin::serialize(&BitSplit, &split, &SESSION)?.expect("BitSplit must serialize");
    let decoded = ArrayPlugin::deserialize(
        &BitSplit,
        ArrayDeserialization::new(
            serialized.serialized_id,
            split.dtype(),
            0,
            &serialized.metadata,
            &[],
            &serialized.children,
        ),
        &SESSION,
    )?;
    assert_eq!(decoded.len(), 0);
    assert_arrays_eq!(decoded, empty, &mut ctx);
    Ok(())
}

#[test]
fn test_decode_rejects_non_nullable() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = PrimitiveArray::from_option_iter([Some(1.0f32), None, Some(-2.5)]);
    let split = BitSplit::split_float_exponent(&input, &mut ctx)?.into_array();
    assert_decode_rejects_non_nullable(&split, &SESSION)
}

#[test]
fn test_decimal_widen_msp_roundtrip_without_widen_on_wire() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal_dtype = DecimalDType::new(76, 2);
    let validity = Validity::from_iter([true, false, true]);
    let narrow_msp = PrimitiveArray::new(buffer![-1i8, 0, 2], validity.clone()).into_array();
    let widen_msp = WidenArray::try_new(
        narrow_msp,
        DType::Primitive(PType::I64, Nullability::Nullable),
    )?
    .into_array();
    let upper = buffer![u64::MAX, 123, 5].into_array();
    let mid = buffer![0u64, 456, 9].into_array();
    let low = buffer![7u64, 789, 11].into_array();

    let split =
        BitSplit::try_new_decimal(widen_msp, vec![upper, mid, low], decimal_dtype)?.into_array();

    let serialized =
        ArrayPlugin::serialize(&BitSplit, &split, &SESSION)?.expect("BitSplit must serialize");
    assert_eq!(serialized.serialized_id, bit_split_id());
    assert_eq!(serialized.children.len(), 4);
    // Child 0 on the wire is the narrow i8 array, NOT a `vortex.widen` wrapper.
    assert_eq!(
        serialized.children[0].dtype(),
        &DType::Primitive(PType::I8, Nullability::Nullable)
    );
    assert!(!serialized.children[0].is::<Widen>());

    let decoded = ArrayPlugin::deserialize(
        &BitSplit,
        ArrayDeserialization::new(
            serialized.serialized_id,
            split.dtype(),
            split.len(),
            &serialized.metadata,
            &[],
            &serialized.children,
        ),
        &SESSION,
    )?;
    let decoded_split = decoded.as_::<BitSplit>();
    let msp_widen = decoded_split
        .first_part()
        .as_opt::<Widen>()
        .expect("narrow stored decimal MSP must restore Widen");
    assert_eq!(msp_widen.values().dtype().as_ptype(), PType::I8);

    let expected = DecimalArray::new(
        Buffer::from(vec![
            i256::from_parts(7, (-1i128 << 64) | i128::from(u64::MAX)),
            i256::ZERO,
            i256::from_parts((9u128 << 64) | 11, (2i128 << 64) | 5),
        ]),
        decimal_dtype,
        validity,
        &mut ctx,
    );
    assert_arrays_eq!(decoded, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::non_primitive_dtype(
    DType::Bool(Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![4, 4], first_part_ptype: None },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "requires a primitive or wide decimal dtype",
)]
#[case::primitive_with_first_part_ptype(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata {
        rotate_left: 0,
        part_bit_widths: vec![8, 8],
        first_part_ptype: Some(PType::I8 as i32),
    },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "only valid for decimal dtypes",
)]
#[case::decimal_with_rotation(
    DType::Decimal(DecimalDType::new(38, 2), Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 1, part_bit_widths: vec![64, 64], first_part_ptype: None },
    vec![buffer![0i64].into_array(), buffer![0u64].into_array()],
    "requires rotate_left == 0",
)]
#[case::decimal_narrow_precision(
    DType::Decimal(DecimalDType::new(18, 2), Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![64, 64], first_part_ptype: None },
    vec![buffer![0i64].into_array(), buffer![0u64].into_array()],
    "requires i128 or i256 canonical width",
)]
#[case::decimal_too_many_lower_parts_for_i128(
    DType::Decimal(DecimalDType::new(38, 2), Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![64, 64, 64], first_part_ptype: None },
    vec![buffer![0i64].into_array(), buffer![0u64].into_array(), buffer![0u64].into_array()],
    "requires 1..=1 lower parts",
)]
#[case::decimal_unsigned_first_part_ptype(
    DType::Decimal(DecimalDType::new(38, 2), Nullability::NonNullable),
    BitSplitMetadata {
        rotate_left: 0,
        part_bit_widths: vec![64, 64],
        first_part_ptype: Some(PType::U8 as i32),
    },
    vec![buffer![0u8].into_array(), buffer![0u64].into_array()],
    "must be a signed integer",
)]
#[case::decimal_non_64_part_width(
    DType::Decimal(DecimalDType::new(38, 2), Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![64, 32], first_part_ptype: None },
    vec![buffer![0i64].into_array(), buffer![0u64].into_array()],
    "width must be 64",
)]
#[case::rotate_left_out_of_range(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 16, part_bit_widths: vec![8, 8], first_part_ptype: None },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "rotate_left (16) must be less than u16 bit width (16)",
)]
#[case::too_few_parts(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![16], first_part_ptype: None },
    vec![buffer![0u16].into_array()],
    "at least 2 parts",
)]
#[case::too_many_parts(
    DType::Primitive(PType::U8, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![1; 9], first_part_ptype: None },
    vec![buffer![0u8].into_array(); 9],
    "at most 8 parts",
)]
#[case::zero_width_part(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![16, 0], first_part_ptype: None },
    vec![buffer![0u16].into_array(), buffer![0u8].into_array()],
    "width (16) must be in 1..16",
)]
#[case::width_overflow_u8(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![300, 8], first_part_ptype: None },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "does not fit in u8",
)]
#[case::widths_sum_too_small(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8], first_part_ptype: None },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "must sum to u32 bit width",
)]
#[case::widths_sum_too_large(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![10, 10], first_part_ptype: None },
    vec![buffer![0u16].into_array(), buffer![0u16].into_array()],
    "sum exceeds u16 bit width",
)]
#[case::missing_child(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8], first_part_ptype: None },
    vec![buffer![0u8].into_array()],
    "expects at least 2 children",
)]
#[case::wrong_first_child_ptype(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8], first_part_ptype: None },
    vec![buffer![0u16].into_array(), buffer![0u8].into_array()],
    "u8",
)]
#[case::nullable_remaining_child(
    DType::Primitive(PType::U16, Nullability::Nullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8], first_part_ptype: None },
    vec![
        PrimitiveArray::from_option_iter([Some(0u8)]).into_array(),
        PrimitiveArray::from_option_iter([Some(0u8)]).into_array(),
    ],
    "u8",
)]
fn test_deserialize_rejects_invalid_inputs(
    #[case] dtype: DType,
    #[case] metadata: BitSplitMetadata,
    #[case] children: Vec<ArrayRef>,
    #[case] expected_error: &str,
) {
    let err = deserialize(&dtype, 1, &metadata, &children)
        .expect_err("malformed bit_split input must be rejected");
    assert!(
        err.to_string().contains(expected_error),
        "expected error containing {expected_error:?}, got: {err}"
    );
}
