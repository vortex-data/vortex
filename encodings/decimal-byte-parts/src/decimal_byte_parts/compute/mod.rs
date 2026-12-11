// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compute on the integer parts of a decimal.
//!
//! Row operations preserve the [part layout](crate). Comparisons and aggregates work on the parts,
//! while operations that need canonical values use the execution fallback.

pub(crate) mod aggregate;
mod between;
mod cast;
mod compare;
mod filter;
pub(crate) mod is_constant;
pub(crate) mod kernel;
mod mask;
mod slice;
mod take;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::compute::conformance::binary_numeric::test_binary_numeric_array;
    use vortex_array::compute::conformance::consistency::test_array_consistency;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::i256;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::DecimalByteParts;
    use crate::DecimalBytePartsArray;
    use crate::decimal_byte_parts::testing::i128_parts;
    use crate::decimal_byte_parts::testing::i256_parts;
    use crate::decimal_byte_parts::testing::widen_msp;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        vortex_aggregates::initialize(&session);
        session
    });

    /// Values needing more than 64 bits, so the encoding carries lower parts.
    fn wide_i128() -> Vec<i128> {
        vec![
            1 << 70,
            -(1 << 70),
            (1 << 64) - 1,
            0,
            99_999_999_999_999_999_999_999_999_999_999_999_999,
        ]
    }

    fn wide_i256() -> Vec<i256> {
        vec![
            i256::from_parts(0, 1),
            i256::from_parts(0, -1),
            i256::from_parts(u128::MAX, 0),
            i256::from_parts(7, 1 << 64),
            i256::from_parts(0, 0),
        ]
    }

    #[rstest]
    // Basic decimal byte parts arrays
    #[case::decimal_i32(DecimalByteParts::try_new(
        widen_msp(
            buffer![100i32, 200, 300, 400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    #[case::decimal_i64(DecimalByteParts::try_new(
        buffer![1000i64, 2000, 3000, 4000, 5000].into_array(),
        DecimalDType::new(19, 4)
    ).unwrap())]
    // Nullable arrays
    #[case::decimal_nullable_i32(DecimalByteParts::try_new(
        widen_msp(
            PrimitiveArray::from_option_iter([Some(100i32), None, Some(300), Some(400), None]).into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    #[case::decimal_nullable_i64(DecimalByteParts::try_new(
        PrimitiveArray::from_option_iter([Some(1000i64), None, Some(3000), Some(4000), None]).into_array(),
        DecimalDType::new(19, 4)
    ).unwrap())]
    // Different precision/scale combinations
    #[case::decimal_high_precision(DecimalByteParts::try_new(
        widen_msp(
            buffer![123456789i32, 987654321, -123456789].into_array(),
            DecimalDType::new(38, 10),
        ).unwrap(),
        DecimalDType::new(38, 10)
    ).unwrap())]
    #[case::decimal_zero_scale(DecimalByteParts::try_new(
        widen_msp(
            buffer![100i32, 200, 300].into_array(),
            DecimalDType::new(10, 0),
        ).unwrap(),
        DecimalDType::new(10, 0)
    ).unwrap())]
    // Edge cases
    #[case::decimal_single(DecimalByteParts::try_new(
        buffer![42i32].into_array(),
        DecimalDType::new(5, 1)
    ).unwrap())]
    #[case::decimal_negative(DecimalByteParts::try_new(
        widen_msp(
            buffer![-100i32, -200, 300, -400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    // Large arrays
    #[case::decimal_large(DecimalByteParts::try_new(
        widen_msp(
            PrimitiveArray::from_iter((0..1500).map(|i| i * 100)).into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    #[case::decimal_large_i64(DecimalByteParts::try_new(
        PrimitiveArray::from_iter((0..2000i64).map(|i| i * 1000000)).into_array(),
        DecimalDType::new(19, 6)
    ).unwrap())]
    // Wide decimals carrying lower parts
    #[case::decimal_i128_one_lower_part(i128_parts(wide_i128(), Validity::NonNullable))]
    #[case::decimal_i128_nullable(i128_parts(wide_i128(), Validity::from_iter([true, false, true, true, false])))]
    #[case::decimal_i256_three_lower_parts(i256_parts(wide_i256(), Validity::NonNullable))]
    #[case::decimal_i256_nullable(i256_parts(wide_i256(), Validity::from_iter([false, true, true, false, true])))]

    fn test_decimal_byte_parts_consistency(#[case] array: DecimalBytePartsArray) {
        let ctx = &mut SESSION.create_execution_ctx();
        test_array_consistency(&array.into_array(), ctx);
    }

    #[rstest]
    #[case::decimal_i32(DecimalByteParts::try_new(
        widen_msp(
            buffer![100i32, 200, 300, 400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    #[case::decimal_nullable_i64(DecimalByteParts::try_new(
        PrimitiveArray::from_option_iter([Some(1000i64), None, Some(3000), Some(4000), None]).into_array(),
        DecimalDType::new(19, 4)
    ).unwrap())]
    #[case::decimal_negative(DecimalByteParts::try_new(
        widen_msp(
            buffer![-100i32, -200, 300, -400, 500].into_array(),
            DecimalDType::new(10, 2),
        ).unwrap(),
        DecimalDType::new(10, 2)
    ).unwrap())]
    #[case::decimal_i128_one_lower_part(i128_parts(wide_i128(), Validity::NonNullable))]
    #[case::decimal_i256_three_lower_parts(i256_parts(wide_i256(), Validity::NonNullable))]
    fn test_decimal_byte_parts_binary_numeric(#[case] array: DecimalBytePartsArray) {
        let ctx = &mut SESSION.create_execution_ctx();
        test_binary_numeric_array(&array.into_array(), ctx);
    }
}
