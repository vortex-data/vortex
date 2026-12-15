// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregate consistency of the core encodings.
//!
//! `test_array_consistency` only checks aggregates when the session registers them, which the
//! core crate's own tests cannot do, so the core encodings are checked here.

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::runend::RunEnd;
use vortex_array::compute::conformance::consistency::test_slice_aggregate_consistency;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ForeignExtDType;
use vortex_array::dtype::i256;
use vortex_array::patches::Patches;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

#[rstest]
#[case::primitive(buffer![5i32, 1, 9, 3, 7, 2, 8].into_array())]
#[case::nullable(
    PrimitiveArray::from_option_iter([Some(4u64), None, Some(1), Some(9), None, Some(6), Some(2)])
        .into_array()
)]
#[case::float_with_nan(buffer![1.5f64, f64::NAN, -2.0, 8.25, f64::NAN, 0.0, 3.5].into_array())]
#[case::nullable_bool(
    BoolArray::from_iter([Some(true), None, Some(false), Some(true), None, Some(false), Some(true)])
        .into_array()
)]
#[case::decimal_i128(
    DecimalArray::new(
        buffer![100i128, -50, 250, 0, 75, -10, 400],
        DecimalDType::new(20, 2),
        Validity::from_iter([true, true, false, true, true, false, true]),
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
)]
#[case::decimal_i256(
    DecimalArray::new(
        buffer![
            i256::from_i128(1000),
            i256::from_i128(-500),
            i256::from_i128(2500),
            i256::from_i128(0),
            i256::from_i128(750),
            i256::from_i128(-100),
            i256::from_i128(4000),
        ],
        DecimalDType::new(50, 4),
        Validity::from_iter([true, false, true, true, false, true, true]),
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
)]
#[case::varbin(
    VarBinArray::from_iter(
        [Some("delta"), None, Some("alpha"), Some("gamma"), None, Some("beta"), Some("epsilon")],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array()
)]
#[case::varbinview(
    VarBinViewArray::from_iter_nullable_str([
        Some("delta"),
        None,
        Some("a_much_longer_string_for_outline_view"),
        Some("gamma"),
        None,
        Some("beta"),
        Some("another_long_outline_string_value"),
    ])
    .into_array()
)]
#[case::constant(ConstantArray::new(7i64, 9).into_array())]
#[case::dict(
    DictArray::new(
        buffer![0u8, 2, 1, 2, 0, 1, 2].into_array(),
        buffer![10i32, -3, 42].into_array(),
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
)]
#[case::chunked(
    ChunkedArray::from_iter([
        buffer![3i16, 1, 4].into_array(),
        buffer![1i16, 5, 9, 2].into_array(),
    ])
    .into_array()
)]
#[case::runend(
    RunEnd::try_new(
        buffer![2u32, 5, 7].into_array(),
        buffer![10i32, -3, 42].into_array(),
        &mut SESSION.create_execution_ctx(),
    )?
    .into_array()
)]
#[case::widen(
    WidenArray::try_new(
        buffer![10i8, -3, 42, 7, -1, 0, 15].into_array(),
        PType::I32.into(),
    )?
    .into_array()
)]
#[case::patched(
    Patched::from_array_and_patches(
        buffer![1i32, 2, 3, 4, 5, 6, 7].into_array(),
        &Patches::new(
            7,
            0,
            buffer![1u32, 4].into_array(),
            buffer![100i32, -50].into_array(),
            None,
            &mut SESSION.create_execution_ctx(),
        )?,
        &mut SESSION.create_execution_ctx(),
    )?
    .into_array()
)]
#[case::extension({
    #[expect(clippy::disallowed_methods, reason = "test-only ID")]
    let ext_dtype = ForeignExtDType::from_parts(
        ExtId::new("test.generic"),
        vec![0],
        DType::Primitive(PType::I32, Nullability::Nullable),
    )?;
    ExtensionArray::new(
        ext_dtype,
        PrimitiveArray::from_option_iter([Some(10i32), None, Some(2), Some(30), None, Some(5), Some(15)])
            .into_array(),
    )
    .into_array()
})]
#[case::struct_array(
    StructArray::try_new(
        FieldNames::from(["a", "b"]),
        vec![
            buffer![5i32, 1, 9, 3, 7, 2, 8].into_array(),
            BoolArray::from_iter([true, false, true, true, false, false, true]).into_array(),
        ],
        7,
        Validity::from_iter([true, false, true, true, true, false, true]),
    )?
    .into_array()
)]
#[case::list(
    ListArray::try_new(
        buffer![1i32, 2, 3, 4, 5, 6, 7, 8].into_array(),
        buffer![0u32, 2, 2, 4, 5, 6, 7, 8].into_array(),
        Validity::from_iter([true, false, true, true, false, true, true]),
        &mut SESSION.create_execution_ctx(),
    )?
    .into_array()
)]
fn core_encodings_aggregate_consistency(#[case] array: ArrayRef) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    test_slice_aggregate_consistency(&array, &mut ctx);

    let sliced = array.slice(1..array.len() - 1)?;
    test_slice_aggregate_consistency(&sliced, &mut ctx);

    // Drop every third row. The filtered array keeps at least five rows, because the consistency
    // check skips shorter inputs.
    let mask = Mask::from_iter((0..array.len()).map(|i| i % 3 != 2));
    let filtered = array.filter(mask)?;
    assert!(
        filtered.len() >= 5,
        "filtered fixture has {} rows, so the consistency check would skip it",
        filtered.len()
    );
    test_slice_aggregate_consistency(&filtered, &mut ctx);
    Ok(())
}
