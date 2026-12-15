// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use prost::Message;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;

use crate::Binned;
use crate::BinnedMetadata;
use crate::test_session;

#[test]
fn unified_pow2_and_explicit_all_int_widths_and_wire_roundtrip() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let n = 12_000usize;

    // 1. Implicit Pow2 on skewed-zero u32 and non-negative nullable i32.
    let u32_vals: Vec<u32> = (0..n)
        .map(|i| match i % 10 {
            0..=5 => 0,
            6..=7 => (i % 8) as u32,
            8 => (i % 1024) as u32,
            _ => (i * 13) as u32,
        })
        .collect();
    let prim_u32 = PrimitiveArray::new(Buffer::from(u32_vals), Validity::NonNullable);
    let enc_pow2 = Binned::encode_pow2_with_options(
        prim_u32.as_view(),
        ByteOptions::op_pha().with_block_size(crate::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert!(enc_pow2.data().is_pow2_table());
    assert_arrays_eq!(
        enc_pow2.clone().into_array(),
        prim_u32.clone().into_array(),
        &mut ctx
    );

    // Wire roundtrip verifies pow2_table == true with 0 explicit table bytes and trailing-children tolerance.
    let ser = Binned
        .serialize(&enc_pow2.clone().into_array(), &session)?
        .expect("Binned serializes pow2");
    let meta = BinnedMetadata::decode(ser.metadata.as_slice())?;
    assert!(meta.pow2_table);
    assert!(meta.lowers.is_empty() && meta.ebits.is_empty());
    let mut children = ser.children.to_vec();
    children.push(PrimitiveArray::from_iter([0u8; 4]).into_array());
    let buffers: Vec<BufferHandle> = ser
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    let rebuilt = Binned.deserialize(
        ArrayDeserialization::new(
            ser.serialized_id,
            prim_u32.dtype(),
            n,
            &ser.metadata,
            &buffers,
            &children,
        ),
        &session,
    )?;
    assert_arrays_eq!(rebuilt, prim_u32.clone().into_array(), &mut ctx);

    // Slice + wire trim roundtrip on Pow2.
    let sliced = enc_pow2.as_array().slice(1_000..9_500)?;
    assert_arrays_eq!(sliced, prim_u32.as_array().slice(1_000..9_500)?, &mut ctx);

    // Non-negative nullable i32 with Pow2 + negative constant compare shortcut.
    let i32_nonneg: Vec<Option<i32>> = (0..n)
        .map(|i| (i % 13 != 0).then_some((i % 2048) as i32))
        .collect();
    let prim_i32_nn = PrimitiveArray::from_option_iter(i32_nonneg);
    let enc_i32_pow2 = Binned::encode_pow2_with_options(
        prim_i32_nn.as_view(),
        ByteOptions::op_pha().with_block_size(crate::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        enc_i32_pow2.clone().into_array(),
        prim_i32_nn.clone().into_array(),
        &mut ctx
    );
    for thresh in [-5i32, 0, 500, 3000] {
        let rhs = ConstantArray::new(Scalar::from(thresh), n).into_array();
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Gt,
        ] {
            let actual =
                enc_i32_pow2
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected =
                prim_i32_nn
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    // Negative signed integers must be rejected by encode_pow2 and handled by Explicit DP.
    let i16_signed: Vec<i16> = (0..n)
        .map(|i| match i % 3 {
            0 => -10_000 + (i % 64) as i16,
            1 => 0,
            _ => 10_000 + (i % 64) as i16,
        })
        .collect();
    let prim_i16 = PrimitiveArray::new(Buffer::from(i16_signed), Validity::NonNullable);
    assert!(Binned::encode_pow2(prim_i16.as_view(), &mut ctx).is_err());
    let enc_i16 = Binned::encode(prim_i16.as_view(), &mut ctx)?;
    assert!(!enc_i16.data().is_pow2_table());
    assert_arrays_eq!(
        enc_i16.into_array(),
        prim_i16.clone().into_array(),
        &mut ctx
    );

    // Pow2 max_ebits == 0 ({0, 1}) fast path with empty raw_bits.
    let binary_u16: Vec<u16> = (0..2_048).map(|i| (i % 2) as u16).collect();
    let prim_bin = PrimitiveArray::new(Buffer::from(binary_u16), Validity::NonNullable);
    let enc_bin = Binned::encode_pow2(prim_bin.as_view(), &mut ctx)?;
    assert_eq!(enc_bin.data().max_ebits(), 0);
    assert!(enc_bin.data().raw_bits().is_empty());
    assert_arrays_eq!(enc_bin.into_array(), prim_bin.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn binned_metadata_golden() {
    check_metadata(
        "binned.metadata",
        &BinnedMetadata {
            offset: 1,
            block_size: 8,
            tz: 2,
            lowers: vec![3],
            ebits: vec![1],
            has_validity: true,
            features: 1,
            pow2_table: true,
        }
        .encode_to_vec(),
    );
}
