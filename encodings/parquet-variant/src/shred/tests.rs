// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use parquet_variant_compute::json_to_variant;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::root;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::VariantShred;
use vortex_session::VortexSession;

use crate::InferredShredding;
use crate::ParquetVariant;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

const ROWS: [&str; 4] = [
    r#"{"kind":"commit","time_us":1,"commit":{"collection":"post","rev":"a"},"tags":["x"]}"#,
    r#"{"kind":"commit","time_us":2,"commit":{"collection":"like","rev":7}}"#,
    r#"{"kind":"identity","time_us":3,"mixed":"text"}"#,
    r#"{"kind":"account","time_us":"late","mixed":4}"#,
];

fn variants() -> VortexResult<ArrayRef> {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(ROWS));
    ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
}

fn utf8() -> DType {
    DType::Utf8(Nullability::Nullable)
}

fn boolean() -> DType {
    DType::Bool(Nullability::Nullable)
}

fn int64() -> DType {
    DType::Primitive(PType::I64, Nullability::Nullable)
}

fn float64() -> DType {
    DType::Primitive(PType::F64, Nullability::Nullable)
}

fn object(fields: &[(&str, DType)]) -> DType {
    DType::Struct(
        StructFields::from_iter(fields.iter().map(|(name, dtype)| (*name, dtype.clone()))),
        Nullability::Nullable,
    )
}

fn shred_into(array: ArrayRef, dtype: DType) -> VortexResult<ArrayRef> {
    VariantShred::try_new(array, dtype)?
        .into_array()
        .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())
}

fn inferred(policy: &InferredShredding) -> VortexResult<Option<DType>> {
    policy.infer_schema(&variants()?, &mut SESSION.create_execution_ctx())
}

fn shredded() -> VortexResult<ArrayRef> {
    let dtype =
        inferred(&InferredShredding::default())?.ok_or_else(|| vortex_err!("nothing to shred"))?;
    shred_into(variants()?, dtype)
}

/// The names of the fields of the shredded child of `array`.
fn shredded_names(array: ArrayRef) -> VortexResult<Vec<String>> {
    let shredded = array
        .execute::<VariantArray>(&mut SESSION.create_execution_ctx())?
        .shredded()
        .ok_or_else(|| vortex_err!("not shredded"))?
        .dtype()
        .clone();
    let DType::Struct(fields, _) = shredded else {
        return Err(vortex_err!("shredded as {shredded}"));
    };
    Ok(fields.names().iter().map(|name| name.to_string()).collect())
}

fn get(array: ArrayRef, path: &[&str], dtype: DType) -> VortexResult<ArrayRef> {
    let path = VariantPath::new(path.iter().map(|name| (*name).into()));
    array
        .apply(&variant_get(root(), path, Some(dtype)))?
        .execute::<ArrayRef>(&mut SESSION.create_execution_ctx())
}

#[test]
fn infers_the_fields_of_one_type() -> VortexResult<()> {
    // `time_us`, `mixed` and `commit.rev` hold two types, and `tags` holds a list.
    assert_eq!(
        inferred(&InferredShredding::default())?,
        Some(object(&[
            ("commit", object(&[("collection", utf8())])),
            ("kind", utf8()),
        ]))
    );
    Ok(())
}

#[test]
fn infers_from_a_bounded_sample() -> VortexResult<()> {
    // Sampling only row 0 sees `commit.rev` as a string and `time_us` as an integer before later
    // rows introduce conflicting types.
    let policy = InferredShredding::default().with_max_sampled_rows(1);
    assert_eq!(
        inferred(&policy)?,
        Some(object(&[
            ("commit", object(&[("collection", utf8()), ("rev", utf8())])),
            ("kind", utf8()),
            ("time_us", int64()),
        ]))
    );
    Ok(())
}

#[test]
fn infers_and_shreds_bool_int64_and_float64_scalars() -> VortexResult<()> {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"ok":true,"count":10,"score":1.5,"mixed_num":1}"#,
        r#"{"ok":false,"count":20,"score":2.25,"mixed_num":2.5}"#,
        r#"{"ok":null,"count":30,"score":3.0,"mixed_num":3}"#,
    ]));
    let array = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let schema = InferredShredding::default()
        .infer_schema(&array, &mut SESSION.create_execution_ctx())?;
    assert_eq!(
        schema,
        Some(object(&[
            ("count", int64()),
            ("ok", boolean()),
            ("score", float64()),
        ]))
    );

    let shredded = shred_into(array.clone(), schema.ok_or_else(|| vortex_err!("missing"))?)?;
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(
        get(shredded.clone(), &["ok"], boolean())?,
        get(array.clone(), &["ok"], boolean())?.execute::<BoolArray>(&mut ctx)?,
        &mut ctx
    );
    assert_arrays_eq!(
        get(shredded.clone(), &["count"], int64())?,
        get(array.clone(), &["count"], int64())?.execute::<PrimitiveArray>(&mut ctx)?,
        &mut ctx
    );
    assert_arrays_eq!(
        get(shredded, &["score"], float64())?,
        get(array, &["score"], float64())?.execute::<PrimitiveArray>(&mut ctx)?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn infers_the_fields_in_the_most_rows() -> VortexResult<()> {
    let policy = InferredShredding::default().with_max_fields(1);
    assert_eq!(inferred(&policy)?, Some(object(&[("kind", utf8())])));
    Ok(())
}

#[test]
fn infers_fields_that_enough_rows_have() -> VortexResult<()> {
    // `commit.collection` is in two rows of four.
    let policy = InferredShredding::default().with_min_presence_percent(75);
    assert_eq!(inferred(&policy)?, Some(object(&[("kind", utf8())])));
    Ok(())
}

#[test]
fn infers_fields_no_deeper_than_the_depth() -> VortexResult<()> {
    let policy = InferredShredding::default().with_max_depth(1);
    assert_eq!(inferred(&policy)?, Some(object(&[("kind", utf8())])));
    Ok(())
}

#[test]
fn infers_nothing_from_values_without_common_fields() -> VortexResult<()> {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(["1", "[1,2]", "\"a\""]));
    let array = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let inferred =
        InferredShredding::default().infer_schema(&array, &mut SESSION.create_execution_ctx())?;
    assert!(inferred.is_none());
    Ok(())
}

#[test]
fn does_not_shred_a_mixed_scalar_and_object_field_as_a_struct() -> VortexResult<()> {
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"kind":"push","payload":"plain"}"#,
        r#"{"kind":"push","payload":"plain"}"#,
        r#"{"kind":"push","payload":{"sub":"nested"}}"#,
    ]));
    let array = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let inferred =
        InferredShredding::default().infer_schema(&array, &mut SESSION.create_execution_ctx())?;
    assert_eq!(inferred, Some(object(&[("kind", utf8())])));
    Ok(())
}

#[test]
fn shreds_by_the_given_schema() -> VortexResult<()> {
    let schema = object(&[("kind", utf8())]);
    assert_eq!(shredded_names(shred_into(variants()?, schema)?)?, ["kind"]);
    Ok(())
}

#[test]
fn shreds_by_the_inferred_schema() -> VortexResult<()> {
    assert_eq!(shredded_names(shredded()?)?, ["commit", "kind"]);
    Ok(())
}

#[rstest]
#[case::unsigned(DType::Primitive(PType::U64, Nullability::Nullable))]
#[case::binary(DType::Binary(Nullability::Nullable))]
#[case::variant(DType::Variant(Nullability::Nullable))]
fn rejects_unsupported_shredding_leaf_types(#[case] leaf: DType) -> VortexResult<()> {
    // Unsupported schemas must fail even if no input row matches the requested field.
    assert!(shred_into(variants()?, object(&[("time_us", leaf)])).is_err());
    Ok(())
}

#[test]
fn does_not_shred_a_shredded_variant() -> VortexResult<()> {
    assert!(shred_into(shredded()?, object(&[("kind", utf8())])).is_err());
    Ok(())
}

#[rstest]
#[case::shredded(&["kind"])]
#[case::nested(&["commit", "collection"])]
#[case::residual(&["mixed"])]
#[case::residual_nested(&["commit", "rev"])]
#[case::missing(&["nope"])]
fn shredding_keeps_the_strings(#[case] path: &[&str]) -> VortexResult<()> {
    let expected = get(variants()?, path, utf8())?
        .execute::<VarBinViewArray>(&mut SESSION.create_execution_ctx())?;
    assert_arrays_eq!(
        get(shredded()?, path, utf8())?,
        expected,
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[rstest]
#[case::residual(&["time_us"])]
#[case::residual_nested(&["commit", "rev"])]
fn shredding_keeps_the_integers(#[case] path: &[&str]) -> VortexResult<()> {
    let int64 = DType::Primitive(PType::I64, Nullability::Nullable);
    let expected = get(variants()?, path, int64.clone())?
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
    assert_arrays_eq!(
        get(shredded()?, path, int64)?,
        expected,
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}
