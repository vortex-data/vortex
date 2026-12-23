// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::error::Error;

use hegel::TestCase;
use hegel::generators as gs;
use hegel::generators::Generator;
use hegel::generators::PrintableGenerator;
use prost::encoding::uint64;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::Columnar;
use vortex_array::EmptyMetadata;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::scalar::Scalar;
use vortex_array::test_harness::ExpectedOutcome;
use vortex_array::test_harness::assert_execution_paths;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::proto::ExprSerializeProtoExt;
use vortex_expr::root;
use vortex_functions::expr::ext_storage;
use vortex_functions::expr::is_null;
use vortex_functions::expr::zip_expr;

use super::json_to_utf8;
use super::utf8_to_json;
use crate::Json;
use crate::SESSION;

/// Wraps text without running JSON grammar validation.
fn wrap_as_json(text: ArrayRef) -> VortexResult<ArrayRef> {
    Ok(ExtensionArray::try_new_from_vtable(Json, EmptyMetadata, text)?.into_array())
}

/// Checks both conversions against the original text with its declared nullability.
#[track_caller]
fn check_preserves_text(utf8: ArrayRef) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json = wrap_as_json(utf8.clone())?;

    for (expression, input, expected) in [
        (utf8_to_json(root()), &utf8, &json),
        (json_to_utf8(root()), &json, &utf8),
    ] {
        assert_execution_paths(
            std::slice::from_ref(input),
            |inputs| inputs[0].clone().apply(&expression),
            ExpectedOutcome::Array(expected.clone()),
            &mut ctx,
        );
    }

    Ok(())
}

/// Generates JSON source text whose original spelling matters to the conversion.
///
/// The nested documents go deeper than the default recursion limit of `serde_json`, which is 128,
/// and their number is outside the `f64` range. Validation must accept both.
fn json_documents() -> impl PrintableGenerator<String> {
    hegel::one_of!(
        gs::sampled_from(&["null", "true", "false", "[]", "{}"]).map(str::to_owned),
        gs::integers::<i64>().map(|value| value.to_string()),
        gs::text()
            .max_size(24)
            .map(|value| serde_json::json!([value]).to_string()),
        gs::integers::<i32>().map(|value| format!(" \t{{ \"z\": {value}.0, \"a\": null }}\r\n")),
        gs::integers::<usize>()
            .min_value(129)
            .max_value(256)
            .map(|depth| format!("{}1e999{}", "[".repeat(depth), "]".repeat(depth))),
    )
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn test_json_text_preserves_text(tc: TestCase) {
    let nullable = tc.draw(gs::booleans());
    let text = if nullable {
        let rows = tc.draw(gs::vecs(gs::optional(json_documents())).max_size(8));
        VarBinViewArray::from_iter_nullable_str(rows)
    } else {
        let rows = tc.draw(gs::vecs(json_documents()).max_size(8));
        VarBinViewArray::from_iter_str(rows)
    };

    check_preserves_text(text.into_array()).vortex_expect("JSON conversions preserve text");
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
// The three-byte character starts at byte 63 and straddles the 64-byte quote limit.
#[hegel::explicit_test_case(malformed = format!("\"{}雪\" false", "a".repeat(62)))]
fn test_json_text_rejects_invalid_json(tc: TestCase) {
    let malformed = tc.draw(hegel::one_of!(
        gs::sampled_from(&["", " ", "{"]).map(str::to_owned),
        json_documents().map(|value| format!("{value} false")),
        json_documents().map(|value| format!("[{value},]")),
        gs::integers::<usize>()
            .max_value(80)
            .map(|padding| format!("\"{}雪\" false", "a".repeat(padding))),
    ));
    check_rejects_invalid_json(&malformed)
        .vortex_expect("invalid JSON must fail with a parser error");
}

#[track_caller]
fn check_rejects_invalid_json(malformed: &str) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let utf8 = VarBinViewArray::from_iter_str([malformed]).into_array();
    let json = wrap_as_json(utf8.clone())?;
    let partially_valid =
        VarBinViewArray::from_iter_nullable_str([Some("null"), None, Some(malformed)]).into_array();
    let partially_valid_json = wrap_as_json(partially_valid.clone())?;

    // Build the expected prefix by counting whole characters against the 64-byte limit.
    let mut prefix = String::new();
    for ch in malformed.chars() {
        if prefix.len() + ch.len_utf8() > 64 {
            break;
        }
        prefix.push(ch);
    }
    let ellipsis = if prefix.len() < malformed.len() {
        "..."
    } else {
        ""
    };
    let quote = format!("got {prefix:?}{ellipsis} ({} bytes)", malformed.len());

    for (expression, input, partially_valid_input) in [
        (utf8_to_json(root()), utf8, partially_valid),
        (json_to_utf8(root()), json, partially_valid_json),
    ] {
        assert_execution_paths(
            std::slice::from_ref(&input),
            |inputs| inputs[0].clone().apply(&expression),
            ExpectedOutcome::Error,
            &mut ctx,
        );

        let error = partially_valid_input
            .apply(&expression)?
            .execute::<Canonical>(&mut ctx)
            .unwrap_err();
        assert!(
            error
                .source()
                .is_some_and(|source| source.is::<serde_json::Error>()),
            "{error}"
        );
        assert!(error.to_string().contains(&quote), "{error}");
    }

    Ok(())
}

#[vortex_hegel::test(test_cases = 50, print_blob = true)]
fn test_json_text_rejects_wrong_input_dtype(tc: TestCase) {
    let nullability = Nullability::from(tc.draw(gs::booleans()));
    let json = ExtDType::<Json>::try_new(EmptyMetadata, nullability)
        .vortex_expect("JSON accepts either nullability");
    let other = tc.draw(gs::sampled_from(&[
        DType::Binary(nullability),
        DType::Bool(nullability),
        DType::Primitive(PType::I64, nullability),
        DType::Primitive(PType::F64, nullability),
    ]));
    let non_utf8 = tc.draw(gs::sampled_from(&[
        DType::Extension(json.erased()),
        other.clone(),
    ]));
    let non_json = tc.draw(gs::sampled_from(&[DType::Utf8(nullability), other]));

    let utf8_error = utf8_to_json(root()).bind(&non_utf8).unwrap_err();
    let json_error = json_to_utf8(root()).bind(&non_json).unwrap_err();

    assert!(
        utf8_error.to_string().contains("Expected UTF-8 text"),
        "{utf8_error}"
    );
    assert!(
        json_error.to_string().contains("Expected JSON"),
        "{json_error}"
    );
}

#[vortex_hegel::test(test_cases = 50, print_blob = true)]
fn test_json_text_proto_round_trip(tc: TestCase) {
    let unknown_value = tc.draw(gs::integers::<u64>());

    check_proto_round_trip(unknown_value)
        .vortex_expect("each JSON conversion round trips by its wire ID");
}

#[track_caller]
fn check_proto_round_trip(unknown_value: u64) -> VortexResult<()> {
    let mut metadata = Vec::new();
    uint64::encode(1, &unknown_value, &mut metadata);
    // The final continuation byte leaves the next field tag incomplete.
    let mut malformed = metadata.clone();
    malformed.push(0x80);

    for (expression, id, sql) in [
        (
            utf8_to_json(root()),
            "vortex.utf8_to_json",
            "utf8_to_json($)",
        ),
        (
            json_to_utf8(root()),
            "vortex.json_to_utf8",
            "json_to_utf8($)",
        ),
    ] {
        let proto = expression.serialize_proto()?;
        assert_eq!(proto.id, id);
        assert_eq!(proto.metadata, Some(Vec::new()));

        let decoded = Expression::from_proto(&proto, &SESSION)?;
        assert_eq!(decoded, expression);
        assert_eq!(decoded.to_string(), sql);

        let mut extended = proto;
        extended.metadata = Some(metadata.clone());
        assert_eq!(Expression::from_proto(&extended, &SESSION)?, expression);

        extended.metadata = Some(malformed.clone());
        let error = Expression::from_proto(&extended, &SESSION).unwrap_err();
        assert!(
            error
                .source()
                .is_some_and(|source| source.is::<prost::DecodeError>()),
            "{error}"
        );
    }

    // The round-trip rewrites emit `ext_storage`, so the JSON session must decode it too.
    for rewritten in [
        ext_storage(utf8_to_json(root())),
        utf8_to_json(ext_storage(root())),
    ] {
        let decoded = Expression::from_proto(&rewritten.serialize_proto()?, &SESSION)?;
        assert_eq!(decoded, rewritten);
    }

    Ok(())
}

/// Null checks read the validity of a branch that a null mask selects without validating its text.
#[test]
fn test_null_check_of_selected_branch_skips_validation() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let utf8 = VarBinViewArray::from_iter_nullable_str([Some(""), None, Some("{")]).into_array();
    let json_dtype = DType::Extension(ExtDType::<Json>::try_new(EmptyMetadata, Nullable)?.erased());
    let branch = zip_expr(
        lit(Scalar::null(DType::Bool(Nullable))),
        lit(Scalar::null(json_dtype)),
        utf8_to_json(root()),
    );

    for (expression, expected) in [
        (is_not_null(branch.clone()), [true, false, true]),
        (is_null(branch), [false, true, false]),
    ] {
        assert_execution_paths(
            std::slice::from_ref(&utf8),
            |inputs| inputs[0].clone().apply(&expression),
            ExpectedOutcome::Array(BoolArray::from_iter(expected).into_array()),
            &mut ctx,
        );
    }

    Ok(())
}

#[vortex_hegel::test(test_cases = 50, print_blob = true)]
#[hegel::explicit_test_case(
    document = "true".to_owned(),
    nullable = false,
    invalid = true,
    constant_len = 8usize
)]
#[hegel::explicit_test_case(
    document = "true".to_owned(),
    nullable = true,
    invalid = false,
    constant_len = 8usize
)]
fn test_json_text_round_trip_validates_once(tc: TestCase) {
    let document = tc.draw(json_documents());
    let nullable = tc.draw(gs::booleans());
    let invalid = tc.draw(gs::booleans());
    let constant_len = tc.draw(gs::integers::<usize>().min_value(2).max_value(32));
    let text = if invalid {
        format!("{document} false")
    } else {
        document
    };

    // A nullable input also holds a null row, which the round trip must keep.
    let utf8 = if nullable {
        VarBinViewArray::from_iter_nullable_str([Some(text.as_str()), None])
    } else {
        VarBinViewArray::from_iter_str([text.as_str()])
    };
    let scalar = Scalar::utf8(text, Nullability::from(nullable));
    let constant = ConstantArray::new(scalar, constant_len).into_array();

    for input in [utf8.into_array(), constant] {
        check_round_trip(input, invalid)
            .vortex_expect("round-trip rewrites preserve validation and constants");
    }
}

/// Checks the expression rewrite and its behavior through array execution.
#[track_caller]
fn check_round_trip(utf8: ArrayRef, invalid: bool) -> VortexResult<()> {
    let constant = utf8.is::<Constant>();
    // A lazy constant exercises the executor's stopping point. Invalid JSON needs unchecked storage
    // so the round trip itself is responsible for rejecting it.
    let json = if constant && !invalid {
        utf8.clone().apply(&utf8_to_json(root()))?
    } else {
        wrap_as_json(utf8.clone())?
    };
    let mut ctx = SESSION.create_execution_ctx();

    if constant {
        let unchecked_json = wrap_as_json(utf8.clone())?;
        let direct = unchecked_json.apply(&json_to_utf8(root()))?;
        check_round_trip_result(direct, &utf8, invalid, true, &mut ctx)?;
    }

    for (input, round_trip, expected) in [
        (
            utf8,
            json_to_utf8(utf8_to_json(root())),
            ext_storage(utf8_to_json(root())),
        ),
        (
            json,
            utf8_to_json(json_to_utf8(root())),
            utf8_to_json(ext_storage(root())),
        ),
    ] {
        let optimized = round_trip.bind(input.dtype())?.optimize()?;
        assert_eq!(optimized, expected.bind(input.dtype())?);

        // Applying the original expression relies on array rewrites, while a scan runs the
        // optimized expression. Both must reject invalid JSON and keep valid text and constants.
        for result in [
            input.clone().apply(&round_trip)?,
            input.clone().apply_bound(&optimized)?,
        ] {
            check_round_trip_result(result, &input, invalid, constant, &mut ctx)?;
        }
    }

    Ok(())
}

/// Checks one execution of a round trip: invalid JSON fails, and valid text comes back unchanged.
#[track_caller]
fn check_round_trip_result(
    result: ArrayRef,
    input: &ArrayRef,
    invalid: bool,
    constant: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if invalid {
        let error = result.execute::<Canonical>(ctx).unwrap_err();
        assert!(
            error.to_string().contains("Expected one JSON document"),
            "{error}"
        );
        return Ok(());
    }

    if constant {
        let columnar = result.clone().execute::<Columnar>(ctx)?.into_array();
        assert!(
            columnar.is::<Constant>(),
            "expected the conversion to preserve the constant, got {columnar}"
        );
    }
    assert_arrays_eq!(result, input, ctx);

    Ok(())
}

#[vortex_hegel::test(test_cases = 50, print_blob = true)]
fn test_json_text_dictionary(tc: TestCase) {
    let documents = [tc.draw(json_documents()), tc.draw(json_documents())];
    let extra_codes =
        tc.draw(gs::vecs(gs::optional(gs::integers::<u8>().max_value(1))).max_size(8));

    for invalid in [
        InvalidValue::Absent,
        InvalidValue::Unused,
        InvalidValue::Used,
    ] {
        check_dictionary(&documents, &extra_codes, invalid)
            .vortex_expect("dictionary conversions validate only the text that rows use");
    }
}

/// The invalid document that [`check_dictionary`] can add after the valid values.
#[derive(Clone, Copy)]
enum InvalidValue {
    /// The dictionary holds only valid documents.
    Absent,
    /// The dictionary holds an invalid document that no code uses.
    Unused,
    /// The dictionary holds an invalid document that a code uses.
    Used,
}

/// Checks both conversions over a dictionary whose first three codes use both `documents`.
///
/// Full dictionaries (`all_values_referenced`) stay encoded through `Dict`'s pushdown rules. An
/// unused invalid value must not fail either conversion, and a used one must.
#[track_caller]
fn check_dictionary(
    documents: &[String; 2],
    extra_codes: &[Option<u8>],
    invalid: InvalidValue,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut values: Vec<&str> = documents.iter().map(String::as_str).collect();
    let mut codes = vec![Some(0u8), None, Some(1)];
    codes.extend_from_slice(extra_codes);
    match invalid {
        InvalidValue::Absent => {}
        InvalidValue::Unused => values.push("true false"),
        InvalidValue::Used => {
            values.push("true false");
            codes.push(Some(2));
        }
    }

    let encoded_values =
        VarBinArray::from_vec(values.clone(), DType::Utf8(Nullability::NonNullable)).into_array();
    let dict = DictArray::try_new(
        PrimitiveArray::from_option_iter(codes.iter().copied()).into_array(),
        encoded_values,
    )?;
    let all_values_referenced = !matches!(invalid, InvalidValue::Unused);
    // SAFETY: The first three codes use both documents, and a used invalid value has its own code.
    let utf8 = unsafe { dict.set_all_values_referenced(all_values_referenced) }.into_array();
    let json = wrap_as_json(utf8.clone())?;

    let expected_utf8 = VarBinViewArray::from_iter_nullable_str(
        codes
            .iter()
            .map(|code| code.map(|index| values[usize::from(index)])),
    )
    .into_array();
    let expected_json = wrap_as_json(expected_utf8.clone())?;

    for (expression, input, expected) in [
        (utf8_to_json(root()), utf8, expected_json),
        (json_to_utf8(root()), json, expected_utf8),
    ] {
        let result = input.apply(&expression)?;
        if matches!(invalid, InvalidValue::Used) {
            let error = result.execute::<Canonical>(&mut ctx).unwrap_err();
            assert!(
                error.to_string().contains("Expected one JSON document"),
                "{error}"
            );
            continue;
        }

        if all_values_referenced {
            let executed = result.clone().execute_until::<Dict>(&mut ctx)?;
            assert!(
                executed.is::<Dict>(),
                "expected the dictionary to stay encoded, got {executed}"
            );
        }
        assert_arrays_eq!(result, expected, &mut ctx);
    }

    Ok(())
}
