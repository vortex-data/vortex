// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arbitrary::Unstructured;
use itertools::Itertools;
use parquet_variant::Variant;
use parquet_variant::VariantBuilder;
use parquet_variant::VariantDecimal4;
use parquet_variant::VariantDecimal8;
use parquet_variant::VariantDecimal16;
use vortex::functions::variant_shred::VariantShred;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::VariantArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_parquet_variant::ParquetVariant;

use crate::SESSION;

pub(crate) fn has_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => has_variant(element),
        DType::Map(map, _) => has_variant(&map.key_dtype()) || has_variant(&map.value_dtype()),
        DType::Struct(fields, _) => fields.fields().any(|field| has_variant(&field)),
        DType::Union(variants, _) => variants.variants().any(|variant| has_variant(&variant)),
        DType::Extension(extension) => has_variant(extension.storage_dtype()),
        _ => false,
    }
}

pub fn unshredded(rows: &[Scalar], nullability: Nullability) -> ArrayRef {
    let null = Scalar::null(DType::Null);
    let values = rows.iter().map(|row| row.as_variant().value());
    let validity = match nullability {
        Nullability::NonNullable => Validity::NonNullable,
        Nullability::Nullable => Validity::from_iter(values.clone().map(|v| v.is_some())),
    };
    let (metadata, value): (Vec<_>, Vec<_>) = values.map(|v| bytes(v.unwrap_or(&null))).unzip();
    let metadata = VarBinViewArray::from_iter_bin(metadata).into_array();
    let value = VarBinViewArray::from_iter_bin(value).into_array();
    ParquetVariant::try_new(validity, metadata, Some(value), None)
        .vortex_expect("parquet variant")
        .into_array()
}

pub fn encode(
    u: &mut Unstructured<'_>,
    rows: &[Scalar],
    nullability: Nullability,
) -> arbitrary::Result<ArrayRef> {
    let mut array = unshredded(rows, nullability);

    let mut ctx = SESSION.create_execution_ctx();
    let values = rows.iter().filter_map(|scalar| scalar.as_variant().value());
    let schemas = values.filter_map(shredding_dtype).collect_vec();
    if !schemas.is_empty() && u.arbitrary()? {
        let schema = u.choose(&schemas)?.clone();
        let shredded = VariantShred::try_new(array, schema)
            .and_then(|shred| shred.into_array().execute::<VariantArray>(&mut ctx));
        array = shredded.vortex_expect("shredding schema").into_array();
    }

    for (row, expected) in rows.iter().enumerate() {
        let actual = array.execute_scalar(row, &mut ctx);
        let actual = actual.vortex_expect("Variant decode");
        if !variant_scalars_equal(&actual, expected) {
            vortex_panic!("Variant row {row} encoded from {expected} decodes to {actual}");
        }
    }
    Ok(array)
}

fn bytes(value: &Scalar) -> (Vec<u8>, Vec<u8>) {
    let mut builder = VariantBuilder::new();
    match value.dtype() {
        DType::Null => builder.append_value(Variant::Null),
        DType::Bool(_) => {
            let value = value.as_bool().value();
            builder.append_value(value.vortex_expect("present bool"));
        }
        DType::Primitive(..) => {
            let value = value.as_primitive().pvalue();
            match value.vortex_expect("present primitive") {
                PValue::I8(value) => builder.append_value(value),
                PValue::I16(value) => builder.append_value(value),
                PValue::I32(value) => builder.append_value(value),
                PValue::I64(value) => builder.append_value(value),
                PValue::F32(value) => builder.append_value(value),
                PValue::F64(value) => builder.append_value(value),
                other => vortex_panic!("{other:?} has no Parquet Variant kind"),
            }
        }
        DType::Decimal(decimal, _) => {
            let unscaled = value.as_decimal().decimal_value();
            let unscaled = unscaled.vortex_expect("present decimal");
            let scale = u8::try_from(decimal.scale()).ok();
            let scale = scale.vortex_expect("scale is not negative");
            let fits = "decimal fits Parquet Variant";
            match decimal.precision() {
                ..=9 => {
                    let unscaled = unscaled.cast::<i32>().vortex_expect(fits);
                    let decimal = VariantDecimal4::try_new(unscaled, scale);
                    builder.append_value(decimal.ok().vortex_expect(fits));
                }
                10..=18 => {
                    let unscaled = unscaled.cast::<i64>().vortex_expect(fits);
                    let decimal = VariantDecimal8::try_new(unscaled, scale);
                    builder.append_value(decimal.ok().vortex_expect(fits));
                }
                _ => {
                    let unscaled = unscaled.cast::<i128>().vortex_expect(fits);
                    let decimal = VariantDecimal16::try_new(unscaled, scale);
                    builder.append_value(decimal.ok().vortex_expect(fits));
                }
            }
        }
        DType::Utf8(_) => {
            let value = value.as_utf8().value().vortex_expect("present string");
            builder.append_value(value.as_str());
        }
        DType::Binary(_) => {
            let value = value.as_binary().value().vortex_expect("present binary");
            builder.append_value(value.as_slice());
        }
        DType::List(..) => {
            let elements = value.as_list().elements().unwrap_or_default();
            let children = elements.iter().map(child_bytes).collect_vec();
            let mut list = builder.new_list();
            for (metadata, child) in &children {
                list.append_value(Variant::new(metadata, child));
            }
            list.finish();
        }
        DType::Struct(..) => {
            let fields = value.as_struct();
            let children = fields.fields_iter().into_iter().flatten();
            let children = children.map(|field| child_bytes(&field)).collect_vec();
            let mut object = builder.new_object();
            for (name, (metadata, child)) in fields.names().iter().zip(&children) {
                object.insert(name.as_ref(), Variant::new(metadata, child));
            }
            object.finish();
        }
        other => vortex_panic!("{other} has no Parquet Variant kind"),
    }
    builder.finish()
}

fn child_bytes(child: &Scalar) -> (Vec<u8>, Vec<u8>) {
    let value = child.as_variant().value();
    bytes(value.vortex_expect("Variant container"))
}

fn shredding_dtype(value: &Scalar) -> Option<DType> {
    let nullable = Nullability::Nullable;
    match value.dtype() {
        DType::Utf8(_) => Some(DType::Utf8(nullable)),
        DType::List(..) => {
            let elements = value.as_list().elements()?;
            let mut dtypes = elements
                .iter()
                .filter_map(|element| shredding_dtype(element.as_variant().value()?));
            Some(DType::List(Arc::new(dtypes.next()?), nullable))
        }
        DType::Struct(..) => {
            let fields = value.as_struct();
            let dtypes = fields.names().iter().zip(fields.fields_iter()?);
            let (names, dtypes): (Vec<FieldName>, Vec<DType>) = dtypes
                .filter_map(|(name, field)| {
                    let schema = shredding_dtype(field.as_variant().value()?)?;
                    Some((name.clone(), schema))
                })
                .unzip();
            let fields = StructFields::new(names.into(), dtypes);
            (fields.nfields() > 0).then(|| DType::Struct(fields, nullable))
        }
        _ => None,
    }
}
