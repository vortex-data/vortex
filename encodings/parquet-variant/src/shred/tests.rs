// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use parquet_variant_compute::json_to_variant;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::root;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_session::VortexSession;

use crate::InferredShredding;
use crate::ParquetVariant;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_functions::initialize(&session);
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

fn object(fields: &[(&str, DType)]) -> DType {
    DType::struct_(fields.iter().cloned(), Nullability::Nullable)
}

fn shred_into(array: ArrayRef, dtype: DType) -> VortexResult<ArrayRef> {
    VariantShred::try_new(array, dtype)?
        .into_array()
        .execute::<VariantArray>(&mut SESSION.create_execution_ctx())
        .map(IntoArray::into_array)
}

fn inferred(policy: &InferredShredding) -> VortexResult<Option<DType>> {
    policy.infer_schema(&variants()?, &mut SESSION.create_execution_ctx())
}

fn shredded() -> VortexResult<ArrayRef> {
    let dtype =
        inferred(&InferredShredding::default())?.ok_or_else(|| vortex_err!("nothing to shred"))?;
    shred_into(variants()?, dtype)
}

fn shredded_names(array: ArrayRef) -> VortexResult<FieldNames> {
    let variant = array.execute::<VariantArray>(&mut SESSION.create_execution_ctx())?;
    let shredded = variant
        .shredded()
        .ok_or_else(|| vortex_err!("not shredded"))?;
    Ok(shredded.dtype().as_struct_fields().names().clone())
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
    // Rows 0 and 2 see both `commit.rev` and `mixed` as strings. A prefix misses both.
    let policy = InferredShredding::default().with_max_sampled_rows(2);
    let mut ctx = SESSION.create_execution_ctx();
    let raw = variants()?;
    let canonical = raw.clone().execute::<VariantArray>(&mut ctx)?.into_array();
    for input in [raw, canonical] {
        assert_eq!(
            policy.infer_schema(&input, &mut ctx)?,
            Some(object(&[
                ("commit", object(&[("collection", utf8()), ("rev", utf8())])),
                ("kind", utf8()),
                ("mixed", utf8()),
            ]))
        );
    }
    Ok(())
}

#[test]
fn presence_threshold_is_inclusive() -> VortexResult<()> {
    let mut rows = vec![r#"{"job":"x"}"#; 40];
    rows[0] = r#"{"job":"x","edge":"a","rare":"r"}"#;
    rows[1] = r#"{"job":"x","edge":"b"}"#;
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let policy = InferredShredding::default();
    let actual = policy.infer_schema(&raw, &mut SESSION.create_execution_ctx())?;
    assert_eq!(actual, Some(object(&[("edge", utf8()), ("job", utf8())])));
    let sparse = policy.with_min_presence_percent(1);
    assert_eq!(
        sparse.infer_schema(&raw, &mut SESSION.create_execution_ctx())?,
        Some(object(&[
            ("edge", utf8()),
            ("job", utf8()),
            ("rare", utf8())
        ]))
    );
    Ok(())
}

#[test]
fn overrides_merge_with_inferred_siblings_within_budget() -> VortexResult<()> {
    let overrides = object(&[("commit", object(&[("operation", utf8())]))]);
    let policy = InferredShredding::default()
        .with_overrides(overrides.clone())
        .with_excluded_paths([VariantPath::field("kind")])
        .with_max_fields(2);
    let commit = object(&[("collection", utf8()), ("operation", utf8())]);
    assert_eq!(inferred(&policy)?, Some(object(&[("commit", commit)])));
    assert_eq!(inferred(&policy.with_max_fields(1))?, Some(overrides));
    Ok(())
}

// Of the inferred fields, only `kind` occurs in all four rows. `commit.collection` occurs twice.
#[rstest]
#[case::field_budget(InferredShredding::default().with_max_fields(1))]
#[case::presence(InferredShredding::default().with_min_presence_percent(75))]
#[case::depth(InferredShredding::default().with_max_depth(1))]
fn inference_limits_select_only_kind(#[case] policy: InferredShredding) -> VortexResult<()> {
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
#[case::integer(DType::Primitive(PType::I64, Nullability::Nullable))]
#[case::boolean(DType::Bool(Nullability::Nullable))]
#[case::variant(DType::Variant(Nullability::Nullable))]
fn shreds_strings_alone(#[case] leaf: DType) -> VortexResult<()> {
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
#[case::shredded(&["kind"], utf8())]
#[case::nested(&["commit", "collection"], utf8())]
#[case::residual_string(&["mixed"], utf8())]
#[case::nested_string(&["commit", "rev"], utf8())]
#[case::missing(&["nope"], utf8())]
#[case::residual_integer(&["time_us"], DType::Primitive(PType::I64, Nullability::Nullable))]
#[case::nested_integer(&["commit", "rev"], DType::Primitive(PType::I64, Nullability::Nullable))]
fn shredding_preserves_extraction(#[case] path: &[&str], #[case] dtype: DType) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let expected = get(variants()?, path, dtype.clone())?.execute::<Canonical>(&mut ctx)?;
    assert_arrays_eq!(get(shredded()?, path, dtype)?, expected, &mut ctx);
    Ok(())
}

#[test]
fn resample_interval_configuration() -> VortexResult<()> {
    let chunk = variants()?.execute::<VariantArray>(&mut SESSION.create_execution_ctx())?;
    let default = InferredShredding::default();
    assert_eq!(default.sample_rows(0, None), Some(1024));
    assert_eq!(default.sample_rows(65_535, Some(&chunk)), None);
    assert_eq!(default.sample_rows(65_536, Some(&chunk)), Some(1024));

    let clamped = InferredShredding::default().with_resample_interval(0);
    assert_eq!(clamped.sample_rows(0, Some(&chunk)), None);
    assert_eq!(clamped.sample_rows(1, Some(&chunk)), Some(1024));

    let custom = InferredShredding::default()
        .with_max_sampled_rows(64)
        .with_resample_interval(4096);
    assert_eq!(custom.sample_rows(4095, Some(&chunk)), None);
    assert_eq!(custom.sample_rows(4096, Some(&chunk)), Some(64));

    let disabled = InferredShredding::default().without_resampling();
    assert_eq!(disabled.sample_rows(0, None), Some(1024));
    assert_eq!(disabled.sample_rows(u64::MAX, Some(&chunk)), None);
    Ok(())
}
