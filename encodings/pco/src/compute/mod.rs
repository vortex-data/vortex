// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod cast;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::compute::conformance::consistency::test_array_consistency;
    use vortex_array::dtype::half::f16;
    use vortex_session::VortexSession;

    use crate::Pco;
    use crate::PcoArray;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        vortex_aggregates::initialize(&session);
        session
    });

    fn pco_f16() -> PcoArray {
        let values = PrimitiveArray::from_iter([
            f16::from_f32(1.5),
            f16::from_f32(-2.25),
            f16::from_f32(0.0),
            f16::from_f32(4.75),
            f16::from_f32(10.0),
        ]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_f32() -> PcoArray {
        let values = PrimitiveArray::from_iter([1.23f32, 4.56, 7.89, 10.11, 12.13]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_f64() -> PcoArray {
        let values = PrimitiveArray::from_iter([100.1f64, 200.2, 300.3, 400.4, 500.5]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_i32() -> PcoArray {
        let values = PrimitiveArray::from_iter([100i32, 200, 300, 400, 500]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_u64() -> PcoArray {
        let values = PrimitiveArray::from_iter([1000u64, 2000, 3000, 4000]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_i16() -> PcoArray {
        let values = PrimitiveArray::from_iter([10i16, 20, 30, 40, 50]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_i32_alt() -> PcoArray {
        let values = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_single() -> PcoArray {
        let values = PrimitiveArray::from_iter([42.42f64]);
        Pco::from_primitive(
            values.as_view(),
            0,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn pco_large() -> PcoArray {
        let values = PrimitiveArray::from_iter(0u32..1000);
        Pco::from_primitive(
            values.as_view(),
            3,
            128,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    #[rstest]
    #[case::f16(pco_f16())]
    #[case::f32(pco_f32())]
    #[case::f64(pco_f64())]
    #[case::i32(pco_i32())]
    #[case::u64(pco_u64())]
    #[case::i16(pco_i16())]
    #[case::i32_alt(pco_i32_alt())]
    #[case::single(pco_single())]
    #[case::large(pco_large())]
    fn test_pco_consistency(#[case] array: PcoArray) {
        test_array_consistency(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
