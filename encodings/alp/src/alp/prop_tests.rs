// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bitwise round trips through the FloatMult and adaptive encoders.

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceKernel;
use vortex_array::assert_arrays_eq;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::multiplier::ALPMultiplier;
use crate::ALP;
use crate::alp_encode_adaptive;
use crate::alp_encode_multiplier;

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn float_mult_preserves_valid_bits(tc: TestCase) {
    if tc.draw(gs::booleans()) {
        check_roundtrip(&tc, || f32::from_bits(tc.draw(gs::integers::<u32>())))
    } else {
        check_roundtrip(&tc, || f64::from_bits(tc.draw(gs::integers::<u64>())))
    }
    .vortex_expect("FloatMult sliced round trip");
}

fn check_roundtrip<T: ALPMultiplier>(tc: &TestCase, draw: impl Fn() -> T) -> VortexResult<()> {
    let session = VortexSession::empty();
    crate::initialize(&session);
    let mut ctx = session.create_execution_ctx();

    // Exercise partial validity words, chunk boundaries and nonzero patch offsets.
    let len = tc.draw(gs::sampled_from(&[
        1_usize, 63, 64, 65, 1023, 1024, 1025, 2051,
    ]));
    let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
    let candidate = draw();
    let scale = if candidate.is_finite() && candidate != T::zero() && tc.draw(gs::booleans()) {
        candidate
    } else {
        let denom = tc.draw(gs::sampled_from(&[-255.0, -3.0, 1.0, 53.0, 60.0]));
        T::from_f64_multiplier(1.0 / denom)?
    };
    let outlier = draw();
    let stride = tc.draw(gs::integers::<usize>().min_value(6).max_value(128));
    let values = Buffer::from_iter((0..len).map(|i| match i % stride {
        0 => outlier,
        1 => T::neg_zero(),
        2 => T::infinity(),
        3 => T::neg_infinity(),
        4 => T::nan(),
        _ => num_traits::cast::<_, T>(i).vortex_expect("small index") * scale,
    }));
    // Leave arbitrary values in the null slots.
    let validity = match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => Validity::NonNullable,
        1 => Validity::AllInvalid,
        _ => {
            let mask = tc.draw(gs::integers::<u64>());
            let offset = tc.draw(gs::integers::<usize>().max_value(63));
            let bits = (0..len + offset).map(|i| mask & (1 << (i % 64)) != 0);
            Validity::from_iter(bits).slice(offset..offset + len)?
        }
    };
    let input = PrimitiveArray::new(values, validity);
    let expected = input.clone().into_array().slice(start..len)?;
    let valid = input.as_view().validity()?.execute_mask(len, &mut ctx)?;
    for encoded in [
        alp_encode_multiplier(input.as_view(), scale.into_f64(), &mut ctx)?,
        alp_encode_adaptive(input.as_view(), &mut ctx)?,
    ] {
        let sliced = <ALP as SliceKernel>::slice(encoded.as_view(), start..len, &mut ctx)?
            .vortex_expect("ALP supports slicing");
        let ser = ArrayPlugin::serialize(&ALP, &sliced, &session)?.vortex_expect("ALP serializes");
        let read = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                ser.serialized_id,
                sliced.dtype(),
                sliced.len(),
                &ser.metadata,
                &[],
                &ser.children,
            ),
            &session,
        )?;
        assert_arrays_eq!(read, expected, &mut ctx);

        // Logical equality alone can miss a changed NaN payload or zero sign.
        let decoded = read.execute::<PrimitiveArray>(&mut ctx)?;
        let original = input.as_slice::<T>();
        for (i, &value) in decoded.as_slice::<T>().iter().enumerate() {
            if valid.value(start + i) {
                assert_eq!(value.to_scale_bits(), original[start + i].to_scale_bits());
            }
        }
    }
    Ok(())
}
