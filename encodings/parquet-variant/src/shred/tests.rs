// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The suite exceeds twenty cases because dictionary ownership, ancestor
//! validity, promotion and fallback are independent per row. Writer tests
//! also check storage and chunk boundaries that in-memory reads cannot cover.

mod unsupported;

use std::sync::Arc;
use std::sync::LazyLock;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use parquet_variant::EMPTY_VARIANT_METADATA_BYTES;
use parquet_variant::Variant as PqVariant;
use parquet_variant::VariantBuilder;
use parquet_variant::VariantMetadata;
use parquet_variant_compute::json_to_variant;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::root;
use vortex_functions::expr::variant_get;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_session::VortexSession;

use super::prepare_unshredding;
use super::shred;
use crate::InferredShredding;
use crate::ParquetVariant;
use crate::ParquetVariantArraySlotsExt;
use crate::unify_variant_shredding;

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

fn list(element: DType) -> DType {
    DType::List(Arc::new(element), Nullability::Nullable)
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

fn typed_field(array: &ArrayRef, name: &str) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let variant = array.as_::<Variant>();
    let object = variant
        .shredded()
        .ok_or_else(|| vortex_err!("not shredded"))?
        .clone()
        .execute::<StructArray>(&mut ctx)?;
    let field = object
        .unmasked_field_by_name(name)?
        .clone()
        .execute::<VariantArray>(&mut ctx)?;
    field
        .shredded()
        .cloned()
        .ok_or_else(|| vortex_err!("{name} is not shredded"))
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
fn infers_fully_typed_strings_without_rebuilding_the_dictionary() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":"longer than an inline view","nested":{"short":"x"}}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let nested = object(&[("short", utf8())]);
    let storage = shred(
        raw.clone(),
        &object(&[("a", utf8()), ("nested", nested.clone())]),
        &mut ctx,
    )?;
    // A valid unsorted dictionary can contain duplicates. Inference needs
    // only the views, and rewriting must preserve both original slots.
    let dictionary = [1, 2, 0, 1, 2, b'x', b'x'];
    assert_eq!(VariantMetadata::try_new(&dictionary)?.len(), 2);
    let input = ParquetVariant::try_new(
        storage.validity()?,
        VarBinViewArray::from_iter_bin([dictionary]).into_array(),
        None,
        storage.as_::<ParquetVariant>().typed_value().cloned(),
    )?
    .into_array();
    let policy = InferredShredding::default().with_max_fields(1);
    assert_eq!(
        policy.infer_schema(&input, &mut ctx)?,
        Some(object(&[("nested", nested)]))
    );
    assert_eq!(
        policy.with_max_depth(1).infer_schema(&input, &mut ctx)?,
        Some(object(&[("a", utf8())]))
    );
    let plain = shred_into(input, raw.dtype().clone())?;
    let metadata = plain
        .as_::<Variant>()
        .core_storage()
        .as_::<ParquetVariant>()
        .metadata()
        .clone()
        .execute::<VarBinViewArray>(&mut ctx)?;
    let views = metadata.resolved_views();
    let dict = VariantMetadata::try_new(views.bytes(0))?.with_full_validation()?;
    assert_eq!(
        dict.iter().collect::<Vec<_>>(),
        ["x", "x", "a", "nested", "short"]
    );
    assert_arrays_eq!(plain, raw, &mut ctx);
    Ok(())
}

#[test]
fn inference_admits_the_same_paths_at_the_node_limit() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // The residual keys alone fill the 16,384-node budget. In row order,
    // the recurring field is visible before most of these keys.
    let rows = (0..128).map(|row| {
        let keys = (0..128)
            .map(|key| format!(r#""k{row}_{key}":1"#))
            .collect::<Vec<_>>()
            .join(",");
        format!(r#"{{"event":"click",{keys}}}"#)
    });
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let schema = object(&[("event", utf8())]);
    let shredded = shred_into(raw.clone(), schema.clone())?;
    let policy = InferredShredding::default();
    let expected = policy.infer_schema(&raw, &mut ctx)?;
    assert_eq!(expected, Some(schema));
    assert_eq!(policy.infer_schema(&shredded, &mut ctx)?, expected);
    Ok(())
}

#[test]
fn inference_combines_typed_and_residual_observations() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
        Some(r#"{"event":{"name":"a","code":"x"},"mixed":"text"}"#),
        Some(r#"{"event":{"name":"b"},"mixed":7}"#),
        None,
        Some(r#"{"event":{"name":"c","code":"z"},"mixed":null}"#),
        Some(r#"{"event":{"name":"d"}}"#),
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let event = object(&[("code", utf8()), ("name", utf8())]);
    let schema = object(&[("event", event.clone()), ("mixed", utf8())]);
    let other = object(&[("event", object(&[("name", utf8())]))]);
    let sample = ChunkedArray::from_iter([
        shred_into(raw.slice(0..3)?, schema)?,
        shred_into(raw.slice(3..4)?, other.clone())?,
        raw.slice(4..5)?,
    ])
    .into_array();
    // code occurs once in a column and once in a residual, among four non-SQL-null rows.
    let policy = InferredShredding::default().with_min_presence_percent(50);
    assert_eq!(
        policy.infer_schema(&sample, &mut ctx)?,
        Some(object(&[("event", event)]))
    );
    assert_eq!(
        policy
            .with_min_presence_percent(51)
            .infer_schema(&sample, &mut ctx)?,
        Some(other)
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
fn plain_target_is_idempotent_and_nested_variant_remains_unsupported() -> VortexResult<()> {
    let raw = variants()?;
    let plain = shred_into(raw.clone(), raw.dtype().clone())?;
    assert!(plain.as_::<Variant>().shredded().is_none());
    assert_arrays_eq!(plain, raw, &mut SESSION.create_execution_ctx());
    let nested = object(&[("kind", raw.dtype().clone())]);
    assert!(shred_into(shredded()?, nested).is_err());
    Ok(())
}

#[test]
fn reuses_complete_fields_when_adding_and_dropping_siblings() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // The first row has no residual after shredding kind. Adding extra must
    // leave it missing there and extract it from the second row.
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"kind":"one"}"#,
        r#"{"kind":"two","extra":"x"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let narrow = object(&[("kind", utf8())]);
    let wide = object(&[("extra", utf8()), ("kind", utf8())]);
    let first = shred_into(raw.clone(), narrow.clone())?;
    let kind = typed_field(&first, "kind")?;
    let added = shred_into(first, wide.clone())?;
    assert_eq!(shredded_names(added.clone())?, ["extra", "kind"]);
    assert!(ArrayRef::ptr_eq(&kind, &typed_field(&added, "kind")?));
    assert_arrays_eq!(
        typed_field(&added, "extra")?,
        get(raw.clone(), &["extra"], utf8())?,
        &mut ctx
    );
    assert_arrays_eq!(added, raw, &mut ctx);

    let same = shred_into(added, wide)?;
    assert!(ArrayRef::ptr_eq(&kind, &typed_field(&same, "kind")?));
    let dropped = shred_into(same, narrow)?;
    assert_eq!(shredded_names(dropped.clone())?, ["kind"]);
    assert!(ArrayRef::ptr_eq(&kind, &typed_field(&dropped, "kind")?));
    assert_arrays_eq!(shred_into(dropped, raw.dtype().clone())?, raw, &mut ctx);
    Ok(())
}

fn dictionary(names: &[&str]) -> Vec<u8> {
    let mut builder = VariantBuilder::new().with_field_names(names.iter().copied());
    builder.append_value(PqVariant::Null);
    builder.finish().0
}

fn string_field<'a>(values: impl IntoIterator<Item = Option<&'a str>>) -> VortexResult<StructArray> {
    let values = VarBinViewArray::from_iter_nullable_str(values);
    StructArray::try_from_iter([("typed_value", values)])
}

#[test]
fn constant_metadata_preserves_projection_and_row_specific_names() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let x_only = dictionary(&["x"]);
    let both = dictionary(&["x", "y"]);
    let x = string_field([Some("a"), Some("b")])?;
    let y = string_field([None, Some("c")])?;
    let projected = StructArray::try_from_iter([("x", x.clone())])?;
    let typed = StructArray::try_from_iter([("x", x), ("y", y)])?.into_array();

    // Project x for unshredding into residual bytes. The caller keeps y typed,
    // so y still needs a dictionary entry on row 1, where it is present,
    // but must not be added to row 0's dictionary.
    for bytes in [&both, &x_only] {
        let scalar = Scalar::binary(bytes.clone(), Nullability::NonNullable);
        let metadata = ConstantArray::new(scalar, 2);
        let input = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata.into_array(),
            None,
            Some(typed.clone()),
        )?;
        let result = prepare_unshredding(input.as_view(), Some(&["x".into()]), &mut ctx)?;
        let actual = result
            .typed_value()
            .ok_or_else(|| vortex_err!("missing projection"))?;
        assert_arrays_eq!(actual, projected, &mut ctx);
        let expected = VarBinViewArray::from_iter_bin([bytes, &both]);
        assert_arrays_eq!(result.metadata(), expected, &mut ctx);
    }
    Ok(())
}

#[test]
fn interleaved_dictionaries_check_names_on_first_use_per_dictionary() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let x = dictionary(&["x"]);
    let y = dictionary(&["y"]);
    let both = dictionary(&["x", "y"]);
    let metadata = VarBinViewArray::from_iter_bin([&x, &y, &x, &y, &x]).into_array();
    for extra in [None, Some("new")] {
        let typed = StructArray::try_from_iter([
            ("x", string_field([Some("a"), None, Some("b"), None, Some("c")])?),
            ("y", string_field([None, Some("d"), extra, Some("e"), None])?),
        ])?;
        let input = ParquetVariant::try_new(
            Validity::NonNullable,
            metadata.clone(),
            None,
            Some(typed.into_array()),
        )?;
        // Seeing y on row 1 says nothing about row 2's dictionary. Only row 2
        // may need a new slot, even though rows 0 and 4 use the same bytes.
        let result = prepare_unshredding(input.as_view(), Some(&["x".into()]), &mut ctx)?;
        let middle = if extra.is_some() { &both } else { &x };
        let expected = VarBinViewArray::from_iter_bin([&x, &y, middle, &y, &x]);
        assert_arrays_eq!(result.metadata(), expected, &mut ctx);
    }
    Ok(())
}

#[test]
fn extends_the_first_dictionary_beyond_the_cache() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut dictionaries: Vec<_> = (0..u64::BITS)
        .map(|i| dictionary(&[&format!("key{i}"), "z"]))
        .collect();
    dictionaries.push(dictionary(&["x"]));
    let metadata = VarBinViewArray::from_iter_bin(&dictionaries);
    let field = string_field(std::iter::repeat_n(Some("v"), dictionaries.len()))?;
    let typed = StructArray::try_from_iter([("z", field)])?;
    let input = ParquetVariant::try_new(
        Validity::NonNullable,
        metadata.into_array(),
        None,
        Some(typed.into_array()),
    )?;
    let result = prepare_unshredding(input.as_view(), None, &mut ctx)?;
    dictionaries[u64::BITS as usize] = dictionary(&["x", "z"]);
    let expected = VarBinViewArray::from_iter_bin(dictionaries);
    assert_arrays_eq!(result.metadata(), expected, &mut ctx);
    Ok(())
}

#[test]
fn validates_metadata_only_on_valid_rows_even_without_present_fields() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let invalid = vec![17, 1, 0, 1, 0xff];
    let metadata = VarBinViewArray::from_iter_bin([dictionary(&["x"]), invalid]).into_array();
    let field = string_field([Some("a"), None])?;
    let typed = StructArray::try_from_iter([("x", field)])?.into_array();
    for valid in [false, true] {
        let input = ParquetVariant::try_new(
            Validity::from_iter([true, valid]),
            metadata.clone(),
            None,
            Some(typed.clone()),
        )?;
        let result = prepare_unshredding(input.as_view(), None, &mut ctx);
        if valid {
            assert!(result.is_err());
        } else {
            let prepared = result?;
            assert_arrays_eq!(prepared.metadata(), metadata, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn demotes_a_field_missing_from_the_metadata_dictionary() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let both = object(&[("kind", utf8()), ("extra", utf8())]);
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"kind":"event","extra":"payload"}"#,
        r#"{"kind":"other","extra":"data","z":{"id":1}}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let storage = shred(raw.clone(), &both, &mut ctx)?;

    // Only the residual supplied dictionary entries. The first dictionary is
    // empty and the second already assigns IDs to z and id.
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{}"#,
        r#"{"z":{"id":1}}"#,
    ]));
    let core = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let core = core.as_::<ParquetVariant>();
    let input = ParquetVariant::try_new(
        storage.validity()?,
        core.metadata().clone(),
        core.value().cloned(),
        storage.as_::<ParquetVariant>().typed_value().cloned(),
    )?
    .into_array()
    .execute::<VariantArray>(&mut ctx)?
    .into_array();
    let target = SESSION.arrow().to_arrow_field("v", input.dtype())?;
    let exported = input.clone().execute_arrow(Some(&target), &mut ctx)?;
    let restored = SESSION.arrow().from_arrow_array(exported, &target)?;
    assert_arrays_eq!(restored, raw, &mut ctx);

    let kind = typed_field(&input, "kind")?;
    let result = shred_into(input, object(&[("kind", utf8())]))?;
    assert_eq!(shredded_names(result.clone())?, ["kind"]);
    assert!(ArrayRef::ptr_eq(&kind, &typed_field(&result, "kind")?));
    assert_arrays_eq!(
        get(result.clone(), &["extra"], utf8())?,
        get(raw.clone(), &["extra"], utf8())?,
        &mut ctx
    );
    assert_arrays_eq!(shred_into(result, raw.dtype().clone())?, raw, &mut ctx);
    Ok(())
}

#[test]
fn hidden_nested_variants_do_not_contribute_dictionary_entries() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |row: &str| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([row]));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    let core = parse(r#"{"id":1}"#)?;
    let child = parse(r#"{"hidden":2}"#)?;
    // The hidden dictionary is independent. Its payload must never be decoded.
    let child = ParquetVariant::try_new(
        Validity::NonNullable,
        child.as_::<ParquetVariant>().metadata().clone(),
        Some(VarBinViewArray::from_iter_bin([b"".as_slice()]).into_array()),
        None,
    )?
    .into_array();
    let object =
        StructArray::try_from_iter_with_validity([("data", child.clone())], Validity::AllInvalid)?;
    let list = ListArray::try_new(
        child.clone(),
        PrimitiveArray::from_iter([0u32, 1]).into_array(),
        Validity::AllInvalid,
        &mut ctx,
    )?;
    // The mask also applies when it precedes the first dictionary owner.
    let fields = StructArray::try_from_iter([("event", child.clone())])?;
    let input = VariantArray::try_new(core.clone(), Some(fields.into_array()))?.into_array();
    let outer = MaskedArray::try_new(input, Validity::AllInvalid, &mut ctx)?.into_array();
    let hidden = unify_variant_shredding(outer, &mut ctx)?;
    assert!(hidden.all_invalid(&mut ctx)?);

    let masked = MaskedArray::try_new(child, Validity::AllInvalid, &mut ctx)?;
    for field in [object.into_array(), list.into_array(), masked.into_array()] {
        let fields = StructArray::try_from_iter([("event", field)])?;
        let input = VariantArray::try_new(core.clone(), Some(fields.into_array()))?.into_array();
        let plain = shred(input, core.dtype(), &mut ctx)?;
        assert_arrays_eq!(
            plain.as_::<ParquetVariant>().metadata().clone(),
            core.as_::<ParquetVariant>().metadata().clone(),
            &mut ctx
        );
        assert_arrays_eq!(plain, core, &mut ctx);
    }
    Ok(())
}

#[test]
fn mixed_nested_chunks_skip_hidden_residuals() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |rows: &[&str]| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    let core = parse(&[r#"{"id":1}"#, r#"{"id":2}"#])?;
    let hidden = shred(
        parse(&[r#"{"a":"x"}"#])?,
        &object(&[("a", utf8())]),
        &mut ctx,
    )?;
    let hidden = ParquetVariant::try_new(
        Validity::NonNullable,
        hidden.as_::<ParquetVariant>().metadata().clone(),
        Some(VarBinViewArray::from_iter_bin([b"".as_slice()]).into_array()),
        hidden.as_::<ParquetVariant>().typed_value().cloned(),
    )?;
    let visible = shred(
        parse(&[r#"{"b":"y"}"#])?,
        &object(&[("b", utf8())]),
        &mut ctx,
    )?;
    let chunks = ChunkedArray::from_iter([hidden.into_array(), visible]);
    let parent = StructArray::try_from_iter_with_validity(
        [("data", chunks)],
        Validity::from_iter([false, true]),
    )?;
    let fields = StructArray::try_from_iter([("event", parent)])?;
    let input = VariantArray::try_new(core.clone(), Some(fields.into_array()))?.into_array();
    let plain = shred(input, core.dtype(), &mut ctx)?;
    let expected = parse(&[r#"{"id":1}"#, r#"{"event":{"data":{"b":"y"}},"id":2}"#])?;
    assert_arrays_eq!(plain, expected, &mut ctx);
    Ok(())
}

#[test]
fn unshreds_fully_typed_nested_storage_without_a_value_column() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |rows: [&str; 2]| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    let core = parse([r#"{"id":1}"#, r#"{"id":2}"#])?;
    // The second physical string is hidden by the nested Variant's validity.
    let child = ParquetVariant::try_new(
        Validity::from_iter([true, false]),
        core.as_::<ParquetVariant>().metadata().clone(),
        None,
        Some(VarBinViewArray::from_iter_str(["click", "hidden"]).into_array()),
    )?;
    let fields = StructArray::try_from_iter([("event", child)])?;
    let input = VariantArray::try_new(core, Some(fields.into_array()))?.into_array();
    let plain = shred_into(input.clone(), input.dtype().clone())?;
    let expected = parse([r#"{"id":1,"event":"click"}"#, r#"{"id":2}"#])?;
    assert_arrays_eq!(plain, expected, &mut ctx);
    Ok(())
}

#[test]
fn remaps_independent_nested_dictionaries_when_unshredding() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |rows: [&str; 3]| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values(rows));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    // ID 0 means "outer" in the first parent and "inner" in its child.
    // The second row already has both names, but in a different order.
    let core = parse([r#"{"outer":1}"#, r#"{"a":1,"z":2}"#, r#"{"x":3}"#])?;
    let child = parse([r#"{"inner":2}"#, r#"[{"z":{"a":3}}]"#, r#"{"x":4}"#])?;
    let fields = StructArray::try_from_iter([("event", child)])?;
    let input = VariantArray::try_new(core, Some(fields.into_array()))?.into_array();
    let plain = shred_into(input.clone(), input.dtype().clone())?;
    let expected = parse([
        r#"{"outer":1,"event":{"inner":2}}"#,
        r#"{"a":1,"z":2,"event":[{"z":{"a":3}}]}"#,
        r#"{"x":3,"event":{"x":4}}"#,
    ])?;
    assert_arrays_eq!(plain, expected, &mut ctx);
    let field = SESSION.arrow().to_arrow_field("v", input.dtype())?;
    let exported = input.execute_arrow(Some(&field), &mut ctx)?;
    let restored = SESSION.arrow().from_arrow_array(exported, &field)?;
    assert_arrays_eq!(restored, expected, &mut ctx);
    Ok(())
}

#[test]
fn remaps_residuals_below_an_independently_shredded_child() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |json: &str| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([json]));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    let core = parse(r#"{"outer":1}"#)?;
    let child = parse(r#"{"data":{"name":"n","extra":2},"id":3}"#)?;
    let typed = shred(
        child,
        &object(&[("data", object(&[("name", utf8())]))]),
        &mut ctx,
    )?;
    let fields = StructArray::try_from_iter([("event", typed)])?;
    let input = VariantArray::try_new(core, Some(fields.into_array()))?.into_array();
    let plain = shred_into(input.clone(), input.dtype().clone())?;
    let expected = parse(r#"{"outer":1,"event":{"data":{"name":"n","extra":2},"id":3}}"#)?;
    assert_arrays_eq!(plain, expected, &mut ctx);
    Ok(())
}

#[test]
fn nested_chunks_share_field_ids_across_siblings() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let parse = |s: &str| -> VortexResult<ArrayRef> {
        let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([s]));
        ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
    };
    // Both children share the original dictionary [event, other, z]. Each
    // chunk folds a different key back into its residual object.
    let original = parse(r#"{"event":1,"other":1,"z":1}"#)?;
    let metadata = original.as_::<ParquetVariant>().metadata().clone();
    let empty = parse("{}")?;
    let residual = original;
    let nested = |name: &str| -> VortexResult<ArrayRef> {
        let input = parse(&format!(r#"{{"event":1,"other":1,"z":1,"{name}":"x"}}"#))?;
        let typed = shred(
            input,
            &object(&[(name, utf8())]),
            &mut SESSION.create_execution_ctx(),
        )?;
        ParquetVariant::try_new(
            residual.validity()?,
            metadata.clone(),
            residual.as_::<ParquetVariant>().value().cloned(),
            typed.as_::<ParquetVariant>().typed_value().cloned(),
        )
        .map(IntoArray::into_array)
    };
    let fields = StructArray::try_from_iter([
        (
            "event",
            ChunkedArray::from_iter([nested("a")?, nested("b")?]),
        ),
        (
            "other",
            ChunkedArray::from_iter([nested("c")?, nested("d")?]),
        ),
    ])?;
    let core = ParquetVariant::try_new(
        empty.validity()?,
        metadata,
        empty.as_::<ParquetVariant>().value().cloned(),
        None,
    )?
    .into_array();
    let core = ChunkedArray::from_iter([core.clone(), core]).into_array();
    let input = VariantArray::try_new(core, Some(fields.into_array()))?.into_array();
    let plain = shred_into(input.clone(), input.dtype().clone())?;
    let expected: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"event":{"a":"x","event":1,"other":1,"z":1},"other":{"c":"x","event":1,"other":1,"z":1}}"#,
        r#"{"event":{"b":"x","event":1,"other":1,"z":1},"other":{"d":"x","event":1,"other":1,"z":1}}"#,
    ]));
    let expected =
        ParquetVariant::from_arrow_variant(&json_to_variant(&expected)?, &SESSION.arrow())?;
    assert_arrays_eq!(plain, expected, &mut ctx);
    Ok(())
}

#[test]
fn unshreds_sliced_list_without_reading_unused_residuals() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"[{"a":"x"}]"#,
        r#"[{"a":"y","z":1}]"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let input = shred_into(raw.clone(), list(object(&[("a", utf8())])))?;
    let variant = input.as_::<Variant>();
    let lists = crate::array::shredded_list(
        variant
            .shredded()
            .ok_or_else(|| vortex_err!("missing list"))?
            .clone(),
        &mut ctx,
    )?;
    // Keep the second element in storage. Its residual refers to z, absent from row 0.
    let first = ListArray::try_new(
        lists.elements().clone(),
        lists.offsets().slice(0..2)?,
        Validity::AllValid,
        &mut ctx,
    )?;
    let sliced = VariantArray::try_new(
        variant.core_storage().slice(0..1)?,
        Some(first.into_array()),
    )?;
    let plain = shred_into(sliced.into_array(), raw.dtype().clone())?;
    assert_arrays_eq!(plain, raw.slice(0..1)?, &mut ctx);
    Ok(())
}

#[test]
fn unshreds_root_list_keys_into_their_owning_rows() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"[{"a":"first"},null,{"a":"second"}]"#,
        "[]",
        r#"[{"b":"third"}]"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let schema = list(object(&[("a", utf8()), ("b", utf8())]));
    let storage = shred(raw.clone(), &schema, &mut ctx)?;
    let input = ParquetVariant::try_new(
        storage.validity()?,
        VarBinViewArray::from_iter_bin([EMPTY_VARIANT_METADATA_BYTES; 3]).into_array(),
        None,
        storage.as_::<ParquetVariant>().typed_value().cloned(),
    )?;
    let plain = shred_into(input.into_array(), raw.dtype().clone())?;
    let metadata = plain
        .as_::<Variant>()
        .core_storage()
        .as_::<ParquetVariant>()
        .metadata()
        .clone()
        .execute::<VarBinViewArray>(&mut ctx)?;
    let views = metadata.resolved_views();
    for (row, expected) in [vec!["a"], vec![], vec!["b"]].iter().enumerate() {
        let dict = VariantMetadata::try_new(views.bytes(row))?;
        assert_eq!(&dict.iter().collect::<Vec<_>>(), expected);
    }
    assert_arrays_eq!(plain, raw, &mut ctx);
    Ok(())
}

#[test]
fn demotes_nested_lists_without_renumbering_residual_fields() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"kind":"event","items":[[],[{"key":"x"}]],"z":{"id":1}}"#,
        r#"{"kind":"empty","items":[null,[]]}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let items = list(list(object(&[("key", utf8())])));
    let schema = object(&[("kind", utf8()), ("items", items)]);
    let storage = shred(raw.clone(), &schema, &mut ctx)?;
    let residual: ArrowArrayRef =
        Arc::new(StringArray::from_iter_values([r#"{"z":{"id":1}}"#, "{}"]));
    let core = ParquetVariant::from_arrow_variant(&json_to_variant(&residual)?, &SESSION.arrow())?;
    let core = core.as_::<ParquetVariant>();
    let input = ParquetVariant::try_new(
        storage.validity()?,
        core.metadata().clone(),
        core.value().cloned(),
        storage.as_::<ParquetVariant>().typed_value().cloned(),
    )?;
    let result = shred_into(input.into_array(), object(&[("kind", utf8())]))?;
    assert_eq!(shredded_names(result.clone())?, ["kind"]);
    assert_arrays_eq!(shred_into(result, raw.dtype().clone())?, raw, &mut ctx);
    Ok(())
}

#[test]
fn reshreds_nested_and_mixed_fields_without_losing_values() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = variants()?;
    let first = shredded()?;
    let kind = typed_field(&first, "kind")?;
    let target = object(&[("kind", utf8()), ("mixed", utf8())]);
    let second = shred_into(first, target.clone())?;
    assert!(ArrayRef::ptr_eq(&kind, &typed_field(&second, "kind")?));
    assert_eq!(shredded_names(second.clone())?, ["kind", "mixed"]);
    assert_arrays_eq!(second, raw, &mut ctx);

    // Reapplying the schema must retain the integer in the mixed field's residual.
    let again = shred_into(second, target)?;
    let plain = shred_into(again, DType::Variant(Nullability::Nullable))?;
    assert!(plain.as_::<Variant>().shredded().is_none());
    assert_arrays_eq!(plain, raw, &mut ctx);
    Ok(())
}

#[test]
fn unification_fills_missing_leaves_without_masking_siblings() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":"one","b":"keep"}"#,
        r#"{"a":"two","b":"also keep","extra":{"n":1}}"#,
        r#"{"b":"three"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(raw.slice(0..1)?, object(&[("a", utf8()), ("b", utf8())]))?;
    let second = shred_into(raw.slice(1..3)?, object(&[("b", utf8())]))?;
    let chunks = ChunkedArray::from_iter([first, second]).into_array();
    let unified = unify_variant_shredding(chunks, &mut ctx)?;
    let typed = unified.as_::<ParquetVariant>().typed_value().unwrap();
    assert!(typed.all_valid(&mut ctx)?);
    // Use plain input as a reference for both direct inference and column reuse.
    let policy = InferredShredding::default();
    let schema = policy.infer_schema(&raw, &mut ctx)?.unwrap();
    assert_eq!(
        policy.infer_schema(&unified, &mut ctx)?,
        Some(schema.clone())
    );
    let reference = shred(raw.clone(), &schema, &mut ctx)?;
    let reshredded = shred(unified.clone(), &schema, &mut ctx)?;
    assert_arrays_eq!(reshredded, reference, &mut ctx);
    let logical = unified.execute::<VariantArray>(&mut ctx)?.into_array();
    assert_arrays_eq!(
        typed_field(&logical, "a")?,
        VarBinViewArray::from_iter_nullable_str([Some("one"), Some("two"), None]),
        &mut ctx
    );
    assert_arrays_eq!(logical, raw, &mut ctx);
    Ok(())
}

#[test]
fn nested_conflict_preserves_compatible_sibling_rows() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":"one","b":"first","c":{"name":"x"}}"#,
        r#"{"c":{"name":"y"},"b":"second"}"#,
        r#"{"a":"two","b":"third"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(
        raw.slice(0..1)?,
        object(&[
            ("a", utf8()),
            ("b", utf8()),
            ("c", object(&[("name", utf8())])),
        ]),
    )?;
    let second = shred_into(raw.slice(1..3)?, object(&[("b", utf8())]))?;
    let chunks = ChunkedArray::from_iter([first, second]).into_array();
    let unified = unify_variant_shredding(chunks, &mut ctx)?;
    let typed = unified.as_::<ParquetVariant>().typed_value().unwrap();
    assert!(
        typed
            .validity()?
            .mask_eq(&Validity::from_iter([true, false, true]), 3, &mut ctx)?
    );
    assert_arrays_eq!(unified, raw, &mut ctx);
    Ok(())
}

#[test]
fn unrelated_leaf_residual_does_not_prevent_promotion() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":1,"b":"one"}"#,
        r#"{"a":"next","b":"keep"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(raw.slice(0..1)?, object(&[("a", utf8()), ("b", utf8())]))?;
    let second = shred_into(raw.slice(1..2)?, object(&[("b", utf8())]))?;
    let unified = unify_variant_shredding(
        ChunkedArray::from_iter([first, second]).into_array(),
        &mut ctx,
    )?;
    assert!(
        unified
            .as_::<ParquetVariant>()
            .typed_value()
            .unwrap()
            .all_valid(&mut ctx)?
    );
    let logical = unified.execute::<VariantArray>(&mut ctx)?.into_array();
    assert_arrays_eq!(
        typed_field(&logical, "b")?,
        VarBinViewArray::from_iter_nullable_str([Some("one"), Some("keep")]),
        &mut ctx
    );
    assert_arrays_eq!(logical, raw, &mut ctx);
    Ok(())
}

#[test]
fn incompatible_residual_only_masks_its_own_row() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":"one","b":"first"}"#,
        r#"{"a":1,"b":"second"}"#,
        r#"{"a":"two","b":"third"}"#,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(raw.slice(0..1)?, object(&[("a", utf8()), ("b", utf8())]))?;
    let second = shred_into(raw.slice(1..3)?, object(&[("b", utf8())]))?;
    let chunks = ChunkedArray::from_iter([first, second]).into_array();
    let unified = unify_variant_shredding(chunks, &mut ctx)?;
    let typed = unified.as_::<ParquetVariant>().typed_value().unwrap();
    assert!(
        typed
            .validity()?
            .mask_eq(&Validity::from_iter([true, false, true]), 3, &mut ctx)?
    );
    assert_arrays_eq!(unified, raw, &mut ctx);
    Ok(())
}

#[rstest]
#[case::compatible(r#""second""#)]
#[case::incompatible("42")]
#[case::variant_null("null")]
fn unifies_shadowed_fields_with_missing_typed_field_ids(#[case] a: &str) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let second_row = format!(r#"{{"a":{a},"b":"typed"}}"#);
    let json: ArrowArrayRef = Arc::new(StringArray::from_iter_values([
        r#"{"a":"first"}"#,
        &second_row,
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(raw.slice(0..1)?, object(&[("a", utf8())]))?;
    let second = shred(raw.slice(1..2)?, &object(&[("b", utf8())]), &mut ctx)?;
    // If a cannot fill the string leaf, merging b back into the residual
    // must extend the dictionary, which only knows a.
    let residual_json: ArrowArrayRef =
        Arc::new(StringArray::from_iter_values([format!(r#"{{"a":{a}}}"#)]));
    let residual =
        ParquetVariant::from_arrow_variant(&json_to_variant(&residual_json)?, &SESSION.arrow())?;
    let residual = residual.as_::<ParquetVariant>();
    let second = ParquetVariant::try_new(
        second.validity()?,
        residual.metadata().clone(),
        residual.value().cloned(),
        second.as_::<ParquetVariant>().typed_value().cloned(),
    )?;
    let chunks = ChunkedArray::from_iter([first, second.into_array()])
        .into_array()
        .execute::<VariantArray>(&mut ctx)?;
    let plain = shred_into(chunks.into_array(), raw.dtype().clone())?;
    assert_arrays_eq!(plain, raw, &mut ctx);
    Ok(())
}

#[test]
fn reshreds_padded_fields_from_different_chunks() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = variants()?;
    let target = object(&[("kind", utf8())]);
    // Only the first row has kind in the typed tree. The same path is in the
    // residual of both a differently shredded chunk and a raw chunk.
    let chunks = ChunkedArray::from_iter([
        shred_into(raw.slice(0..1)?, target.clone())?,
        shred_into(raw.slice(1..3)?, object(&[("mixed", utf8())]))?,
        raw.slice(3..4)?,
    ])
    .into_array();
    let policy = InferredShredding::default().with_min_presence_percent(100);
    assert_eq!(
        policy.infer_schema(&chunks, &mut ctx)?,
        Some(target.clone())
    );

    let result = shred_into(chunks, target)?;
    assert_eq!(shredded_names(result.clone())?, ["kind"]);
    assert!(typed_field(&result, "kind")?.all_valid(&mut ctx)?);
    assert_arrays_eq!(result, raw, &mut ctx);
    Ok(())
}

#[test]
fn reshredding_preserves_sql_null_variant_null_and_missing_fields() -> VortexResult<()> {
    let json: ArrowArrayRef = Arc::new(StringArray::from(vec![
        None,
        Some("null"),
        Some("{}"),
        Some(r#"{"a":null}"#),
        Some(r#"{"a":["one",null,3],"b":"two"}"#),
        Some(r#""scalar""#),
    ]));
    let raw = ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())?;
    let first = shred_into(raw.clone(), object(&[("a", list(utf8()))]))?;
    let second = shred_into(first, object(&[("b", utf8())]))?;
    let plain = shred_into(second, DType::Variant(Nullability::NonNullable))?;
    assert_arrays_eq!(plain, raw, &mut SESSION.create_execution_ctx());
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
