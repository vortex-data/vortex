// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::root;

use crate::Enum;
use crate::EnumMetadata;
use crate::SESSION;
use crate::enum_to_utf8;
use crate::tests::enum_array;
use crate::utf8_to_enum;

fn check_round_trip(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let variants = tc.draw(
        gs::vecs(gs::text().alphabet("a雪").max_size(2))
            .max_size(4)
            .unique(true),
    );
    let variants = variants.iter().map(String::as_str).collect::<Vec<_>>();
    let len = tc.draw(gs::integers::<usize>().max_value(8));
    let last_code = u32::try_from(variants.len())?.checked_sub(1);
    let codes = (0..len)
        .map(|_| {
            let last_code = last_code?;
            tc.draw(gs::booleans())
                .then(|| tc.draw(gs::integers::<u32>().max_value(last_code)))
        })
        .collect::<Vec<_>>();
    let input = enum_array(&variants, &codes)?;

    let text = input.clone().apply(&enum_to_utf8(root()))?;
    let expected_text = VarBinViewArray::from_iter_nullable_str(
        codes
            .iter()
            .map(|code| code.map(|code| variants[code as usize])),
    );
    assert_arrays_eq!(text, expected_text, &mut ctx);

    let metadata = EnumMetadata::try_new(&variants)?;
    assert_arrays_eq!(
        text.apply(&utf8_to_enum(root(), metadata))?,
        input,
        &mut ctx
    );
    Ok(())
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn test_enum_utf8_round_trip(tc: TestCase) {
    check_round_trip(&tc).vortex_expect("enum values must round-trip through UTF-8 text");
}

#[rstest]
#[case::nullable(Nullability::Nullable)]
#[case::non_nullable(Nullability::NonNullable)]
fn test_empty_utf8_round_trip(#[case] nullability: Nullability) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = Canonical::empty(&DType::Utf8(nullability)).into_array();
    let metadata = EnumMetadata::try_new(["red"])?;

    let encoded = input.clone().apply(&utf8_to_enum(root(), metadata))?;
    assert_eq!(encoded.dtype().nullability(), nullability);
    assert_arrays_eq!(encoded.apply(&enum_to_utf8(root()))?, input, &mut ctx);

    Ok(())
}

#[test]
fn test_enum_to_utf8_rejects_invalid_code() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = enum_array(&["red", "green"], &[Some(0), Some(2)])?;

    let result = input
        .apply(&enum_to_utf8(root()))?
        .execute::<VarBinViewArray>(&mut ctx);
    assert!(result.is_err_and(|error| {
        error
            .to_string()
            .contains("enum code must be less than the variant count 2, got 2")
    }));
    Ok(())
}

#[test]
fn test_enum_to_utf8_ignores_null_codes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let storage = PrimitiveArray::new(
        buffer![0u32, u32::MAX, 1],
        Validity::from_iter([true, false, true]),
    );
    let input = ExtensionArray::try_new_from_vtable(
        Enum,
        EnumMetadata::try_new(["red", "green"])?,
        storage.into_array(),
    )?
    .into_array();

    assert_arrays_eq!(
        input.apply(&enum_to_utf8(root()))?,
        VarBinViewArray::from_iter_nullable_str([Some("red"), None, Some("green")]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_utf8_to_enum_rejects_unknown_value() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = VarBinViewArray::from_iter_nullable_str([Some("a"), None, Some("c")]).into_array();
    let metadata = EnumMetadata::try_new(["a", "b"])?;

    let result = input
        .apply(&utf8_to_enum(root(), metadata))?
        .execute::<ExtensionArray>(&mut ctx);
    assert!(result.is_err_and(|error| {
        error
            .to_string()
            .contains(r#"must be one of the variants ["a", "b"], got "c""#)
    }));
    Ok(())
}

#[test]
fn test_utf8_to_enum_ignores_unused_variants() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let variants = ["a", "b", "c"];
    let input = VarBinViewArray::from_iter_nullable_str([Some("c"), None, Some("c")]).into_array();

    let result = input.apply(&utf8_to_enum(root(), EnumMetadata::try_new(variants)?))?;
    assert_arrays_eq!(
        result,
        enum_array(&variants, &[Some(2), None, Some(2)])?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_no_variants_hold_only_nulls() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = enum_array(&[], &[None, None])?;

    let text = input.clone().apply(&enum_to_utf8(root()))?;
    assert_arrays_eq!(
        text,
        VarBinViewArray::from_iter_nullable_str([None::<&str>, None]),
        &mut ctx
    );

    let metadata = EnumMetadata::try_new(Vec::<&str>::new())?;
    assert_arrays_eq!(
        text.apply(&utf8_to_enum(root(), metadata))?,
        input,
        &mut ctx
    );
    Ok(())
}
