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
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::test_harness::assert_decode_rejects_non_nullable;
use vortex_array::test_harness::check_metadata;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BitSplit;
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

#[rstest]
#[case::non_primitive_dtype(
    DType::Bool(Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![4, 4] },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "requires a primitive dtype",
)]
#[case::rotate_left_out_of_range(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 16, part_bit_widths: vec![8, 8] },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "rotate_left (16) must be less than u16 bit width (16)",
)]
#[case::too_few_parts(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![16] },
    vec![buffer![0u16].into_array()],
    "at least 2 parts",
)]
#[case::too_many_parts(
    DType::Primitive(PType::U8, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![1; 9] },
    vec![buffer![0u8].into_array(); 9],
    "at most 8 parts",
)]
#[case::zero_width_part(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![16, 0] },
    vec![buffer![0u16].into_array(), buffer![0u8].into_array()],
    "width (16) must be in 1..16",
)]
#[case::width_overflow_u8(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![300, 8] },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "does not fit in u8",
)]
#[case::widths_sum_too_small(
    DType::Primitive(PType::U32, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8] },
    vec![buffer![0u8].into_array(), buffer![0u8].into_array()],
    "must sum to u32 bit width",
)]
#[case::widths_sum_too_large(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![10, 10] },
    vec![buffer![0u16].into_array(), buffer![0u16].into_array()],
    "sum exceeds u16 bit width",
)]
#[case::missing_child(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8] },
    vec![buffer![0u8].into_array()],
    "expects at least 2 children",
)]
#[case::wrong_first_child_ptype(
    DType::Primitive(PType::U16, Nullability::NonNullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8] },
    vec![buffer![0u16].into_array(), buffer![0u8].into_array()],
    "u8",
)]
#[case::nullable_remaining_child(
    DType::Primitive(PType::U16, Nullability::Nullable),
    BitSplitMetadata { rotate_left: 0, part_bit_widths: vec![8, 8] },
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
