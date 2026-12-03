// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::DictionaryArray;
use arrow_array::Int8Array;
use arrow_array::Int32Array;
use arrow_array::LargeStringArray;
use arrow_array::ListArray;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::StructArray;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_buffer::NullBuffer;
use arrow_buffer::OffsetBuffer;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::Enum;
use crate::EnumMetadata;

fn session() -> VortexSession {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
}

fn enum_dtype(variants: &[impl AsRef<str>], nullability: Nullability) -> VortexResult<DType> {
    let metadata = EnumMetadata::try_new(variants)?;
    Ok(DType::Extension(
        ExtDType::<Enum>::try_new(metadata, nullability)?.erased(),
    ))
}

/// An ordered dictionary of `values` with `keys`, and its nullable field.
fn ordered_dictionary(
    values: ArrowArrayRef,
    keys: &[Option<u32>],
) -> VortexResult<(ArrowArrayRef, Field)> {
    let dict = DictionaryArray::try_new(UInt32Array::from(keys.to_vec()), values)?;
    let field = Field::new("e", dict.data_type().clone(), true).with_dict_is_ordered(true);
    Ok((Arc::new(dict), field))
}

fn strings(values: &[&str]) -> ArrowArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

fn check_round_trip(tc: &TestCase) -> VortexResult<()> {
    let session = session();
    let mut ctx = session.create_execution_ctx();

    let variants: Vec<String> = tc.draw(
        gs::vecs(gs::text().alphabet("a雪").max_size(2))
            .max_size(4)
            .unique(true),
    );
    let nullable = tc.draw(gs::booleans());
    // A non-nullable enum without variants can only be empty.
    let len = if variants.is_empty() && !nullable {
        0
    } else {
        tc.draw(gs::integers::<usize>().max_value(8))
    };
    let max_code = u32::try_from(variants.len().saturating_sub(1))?;
    let keys: Vec<Option<u32>> = (0..len)
        .map(|_| {
            let is_null = variants.is_empty() || (nullable && tc.draw(gs::booleans()));
            (!is_null).then(|| tc.draw(gs::integers::<u32>().max_value(max_code)))
        })
        .collect();
    let values: ArrowArrayRef = match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => Arc::new(StringArray::from_iter_values(&variants)),
        1 => Arc::new(LargeStringArray::from_iter_values(&variants)),
        _ => Arc::new(StringViewArray::from_iter_values(&variants)),
    };
    let (array, field) = ordered_dictionary(values, &keys)?;
    let field = field.with_nullable(nullable);

    let imported = session
        .arrow()
        .from_arrow_array(Arc::clone(&array), &field)?;
    let nullability = Nullability::from(nullable);
    let codes = if nullable {
        PrimitiveArray::from_option_iter(keys).into_array()
    } else {
        PrimitiveArray::from_iter(keys.into_iter().flatten()).into_array()
    };
    let expected = ExtensionArray::try_new(
        enum_dtype(&variants, nullability)?
            .as_extension_opt()
            .vortex_expect("enum dtype is an extension")
            .clone(),
        codes,
    )?;
    assert_arrays_eq!(imported, expected, &mut ctx);

    let inferred = session.arrow().to_arrow_field("e", imported.dtype())?;
    assert_eq!(inferred.dict_is_ordered(), Some(true));
    assert_eq!(
        inferred.data_type(),
        &DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8))
    );
    assert_eq!(inferred.is_nullable(), nullable);

    let exported = imported.execute_arrow(Some(&field), &mut ctx)?;
    assert_eq!(exported.data_type(), array.data_type());
    let exported = exported.as_dictionary::<UInt32Type>();
    let original = array.as_dictionary::<UInt32Type>();
    assert_eq!(exported.keys(), original.keys());
    assert_eq!(exported.values().to_data(), original.values().to_data());

    Ok(())
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn test_ordered_dictionary_round_trips(tc: TestCase) {
    check_round_trip(&tc)
        .vortex_expect("an ordered dictionary must round-trip through vortex.enum");
}

#[rstest]
#[case::duplicate_variants(strings(&["a", "b", "a"]), "must be unique")]
#[case::null_variant(
    Arc::new(StringArray::from(vec![Some("a"), None])),
    "must not contain nulls"
)]
#[case::non_string_values(
    Arc::new(Int32Array::from(vec![1, 2])),
    "no registered plugin imports"
)]
fn test_import_rejects_invalid_dictionary(
    #[case] values: ArrowArrayRef,
    #[case] message: &str,
) -> VortexResult<()> {
    let (array, field) = ordered_dictionary(values, &[Some(0)])?;
    let result = session().arrow().from_arrow_array(array, &field);
    assert!(result.is_err_and(|error| error.to_string().contains(message)));
    Ok(())
}

#[test]
fn test_import_field_needs_dictionary_data() -> VortexResult<()> {
    let (_, field) = ordered_dictionary(strings(&["a"]), &[])?;
    let result = session().arrow().from_arrow_field(&field);
    assert!(result.is_err_and(|error| {
        error
            .to_string()
            .contains("variants are only known from the dictionary data")
    }));
    Ok(())
}

#[test]
fn test_import_keeps_unused_variants() -> VortexResult<()> {
    let session = session();
    let mut ctx = session.create_execution_ctx();
    let (array, field) = ordered_dictionary(strings(&["low", "mid", "high"]), &[Some(2)])?;

    let imported = session.arrow().from_arrow_array(array, &field)?;
    assert_eq!(
        imported.dtype(),
        &enum_dtype(&["low", "mid", "high"], Nullability::Nullable)?
    );

    let exported = imported.execute_arrow(None, &mut ctx)?;
    assert_eq!(
        exported.as_dictionary::<UInt32Type>().values().as_ref(),
        strings(&["low", "mid", "high"]).as_ref()
    );
    Ok(())
}

#[test]
fn test_different_dictionaries_give_different_dtypes() -> VortexResult<()> {
    let session = session();
    let (left, field) = ordered_dictionary(strings(&["a", "b"]), &[Some(0)])?;
    let (right, _) = ordered_dictionary(strings(&["b", "a"]), &[Some(1)])?;

    let left = session.arrow().from_arrow_array(left, &field)?;
    let right = session.arrow().from_arrow_array(right, &field)?;
    assert_ne!(left.dtype(), right.dtype());
    Ok(())
}

#[test]
fn test_compare_orders_by_variant_position() -> VortexResult<()> {
    let session = session();
    let mut ctx = session.create_execution_ctx();
    let (left, field) = ordered_dictionary(strings(&["d", "a"]), &[Some(0), Some(1)])?;
    let (right, _) = ordered_dictionary(strings(&["d", "a"]), &[Some(1), Some(0)])?;

    let left = session.arrow().from_arrow_array(left, &field)?;
    let right = session.arrow().from_arrow_array(right, &field)?;
    let result = left.compare(right, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([Some(true), Some(false)]),
        &mut ctx
    );
    Ok(())
}

/// `[["b", "a"], null, ["a"]]`, with the enum as the list element.
fn list_of(dict: ArrowArrayRef) -> VortexResult<(ArrowArrayRef, Field)> {
    let element =
        Arc::new(Field::new("item", dict.data_type().clone(), false).with_dict_is_ordered(true));
    let list = ListArray::try_new(
        Arc::clone(&element),
        OffsetBuffer::from_lengths([2, 0, 1]),
        dict,
        Some(NullBuffer::from(vec![true, false, true])),
    )?;
    Ok((Arc::new(list), Field::new_list("l", element, true)))
}

/// `[{e: "b"}, {e: "a"}, {e: "a"}]`, with the enum as a struct field.
fn struct_of(dict: ArrowArrayRef) -> VortexResult<(ArrowArrayRef, Field)> {
    let fields = Fields::from(vec![
        Field::new("e", dict.data_type().clone(), false).with_dict_is_ordered(true),
    ]);
    let array = StructArray::try_new(fields.clone(), vec![dict], None)?;
    Ok((Arc::new(array), Field::new_struct("s", fields, false)))
}

/// Pandas gives ordered categoricals the narrowest signed keys, which import as `u32` codes and
/// export back as `UInt32` keys.
#[rstest]
#[case::list_element(list_of)]
#[case::struct_field(struct_of)]
fn test_nested_ordered_dictionary_round_trips(
    #[case] nest: fn(ArrowArrayRef) -> VortexResult<(ArrowArrayRef, Field)>,
) -> VortexResult<()> {
    let session = session();
    let mut ctx = session.create_execution_ctx();
    let values = strings(&["a", "b"]);
    let (array, field) = nest(Arc::new(DictionaryArray::try_new(
        Int8Array::from(vec![1, 0, 0]),
        Arc::clone(&values),
    )?))?;
    let (expected, expected_field) = nest(Arc::new(DictionaryArray::try_new(
        UInt32Array::from(vec![1, 0, 0]),
        values,
    )?))?;

    let imported = session.arrow().from_arrow_array(array, &field)?;
    assert_eq!(
        session
            .arrow()
            .to_arrow_field("x", imported.dtype())?
            .data_type(),
        expected_field.data_type()
    );

    let exported = imported.execute_arrow(Some(&expected_field), &mut ctx)?;
    assert_eq!(exported.to_data(), expected.to_data());
    Ok(())
}

/// An export without a target keeps the ordered flag on a nested enum, so it imports back as an
/// enum.
#[rstest]
#[case::list_element(list_of)]
#[case::struct_field(struct_of)]
fn test_nested_default_export_round_trips(
    #[case] nest: fn(ArrowArrayRef) -> VortexResult<(ArrowArrayRef, Field)>,
) -> VortexResult<()> {
    let session = session();
    let mut ctx = session.create_execution_ctx();
    let dict = DictionaryArray::try_new(UInt32Array::from(vec![1, 0, 0]), strings(&["a", "b"]))?;
    let (array, field) = nest(Arc::new(dict))?;

    let imported = session.arrow().from_arrow_array(array, &field)?;
    let exported = imported.clone().execute_arrow(None, &mut ctx)?;
    let field = field.with_data_type(exported.data_type().clone());
    let reimported = session.arrow().from_arrow_array(exported, &field)?;
    assert_eq!(reimported.dtype(), imported.dtype());
    Ok(())
}
