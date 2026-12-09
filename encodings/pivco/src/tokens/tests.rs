// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::PivcoTokens;
use crate::ByteOptions;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

/// Zipf-like token ids over a 4096-symbol alphabet, as a substring dictionary produces.
fn tokens(len: usize, nullable: bool) -> PrimitiveArray {
    let mut rng = StdRng::seed_from_u64(7);
    let values: Buffer<u16> = (0..len)
        .map(|_| {
            // The square of a uniform value skews the ids towards zero.
            let r: u32 = rng.random_range(0..4096);
            u16::try_from(r * r / 4096).unwrap_or(u16::MAX)
        })
        .collect();
    let validity = if nullable {
        Validity::from_iter((0..len).map(|i| i % 7 != 3))
    } else {
        Validity::NonNullable
    };
    PrimitiveArray::new(values, validity)
}

#[rstest]
#[case::non_nullable(false)]
#[case::nullable(true)]
fn round_trips_and_shrinks(#[case] nullable: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = tokens(50_000, nullable);
    let encoded = PivcoTokens::encode(input.as_view(), ByteOptions::pha(), &mut ctx)?;
    assert!(
        encoded.nbytes() * 10 < input.nbytes() * 9,
        "{} >= 90% of {}",
        encoded.nbytes(),
        input.nbytes()
    );
    assert_arrays_eq!(
        encoded.clone().into_array(),
        input.clone().into_array(),
        &mut ctx
    );
    for index in [0, 1, 4_095, 33_333, 49_999] {
        assert_eq!(
            encoded.as_view().array().execute_scalar(index, &mut ctx)?,
            input.as_view().array().execute_scalar(index, &mut ctx)?,
            "scalar_at({index})"
        );
    }
    Ok(())
}

#[test]
fn serde_round_trips() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = tokens(20_000, true);
    let encoded = PivcoTokens::encode(input.as_view(), ByteOptions::pha(), &mut ctx)?.into_array();
    let encoded = encoded.optimize_ctx(&*SESSION)?;
    let array_ctx = ArrayContext::empty();
    let buffers = encoded.serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;
    let mut concat = ByteBufferMut::empty();
    for buffer in buffers {
        concat.extend_from_slice(buffer.as_ref());
    }
    let decoded = SerializedArray::try_from(concat.freeze())?.decode(
        encoded.dtype(),
        encoded.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    assert_arrays_eq!(decoded, input.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn empty_array() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = PrimitiveArray::new(Buffer::<u16>::empty(), Validity::NonNullable);
    let encoded = PivcoTokens::encode(input.as_view(), ByteOptions::pha(), &mut ctx)?;
    assert_eq!(encoded.len(), 0);
    assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);
    Ok(())
}

#[rstest]
#[case::non_nullable(false)]
#[case::nullable(true)]
fn compares_match_canonical(#[case] nullable: bool) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = tokens(5_000, nullable).into_array();
    let encoded = PivcoTokens::encode(
        input.clone().execute::<PrimitiveArray>(&mut ctx)?.as_view(),
        ByteOptions::pha(),
        &mut ctx,
    )?
    .into_array();
    // A value in the low-byte-only range, one sharing a high byte with others, and one absent.
    for value in [7u16, 0x0310, 0xFFFF] {
        let rhs = ConstantArray::new(Scalar::from(value), input.len()).into_array();
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ] {
            let actual = encoded
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?
                .execute::<BoolArray>(&mut ctx)?;
            let expected = input.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual.into_array(), expected, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn slices_filters_and_takes_match_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = tokens(5_000, true).into_array();
    let encoded = PivcoTokens::encode(
        input.clone().execute::<PrimitiveArray>(&mut ctx)?.as_view(),
        ByteOptions::pha(),
        &mut ctx,
    )?
    .into_array();
    assert_arrays_eq!(
        encoded.slice(1_234..4_321)?,
        input.slice(1_234..4_321)?,
        &mut ctx
    );
    let mask = Mask::from_iter((0..input.len()).map(|i| i % 3 == 1));
    assert_arrays_eq!(encoded.filter(mask.clone())?, input.filter(mask)?, &mut ctx);
    let indices = PrimitiveArray::from_iter([4_999u32, 0, 17, 17, 2_500]).into_array();
    assert_arrays_eq!(
        encoded.take(indices.clone())?,
        input.take(indices)?,
        &mut ctx
    );
    Ok(())
}
