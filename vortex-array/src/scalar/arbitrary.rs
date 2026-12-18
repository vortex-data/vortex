// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter;

use arbitrary::Error::IncorrectFormat;
use arbitrary::Result;
use arbitrary::Unstructured;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;

use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::NativeDecimalType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::half::f16;
use crate::match_each_decimal_value_type;
use crate::scalar::DecimalValue;
use crate::scalar::PValue;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;

/// Extension dtype id and a function that generates a scalar for a given
/// extension dtype. Output scalar has DType::Extension.
/// Useful where a random storage scalar is mostly invalid for an extension,
/// e.g. Enum
pub type ExtScalarGen = (ExtId, fn(&mut Unstructured, &ExtDTypeRef) -> Result<Scalar>);

const VARIANT_DEPTH: usize = 2;
const VARIANT_MAX_CHILDREN: usize = 3;
const VARIANT_PTYPES: [PType; 6] = [
    PType::I8, // unsigned values don't bring more corner cases
    PType::I16,
    PType::I32,
    PType::I64,
    PType::F32,
    PType::F64,
];
const VARIANT_DECIMAL_PRECISIONS: [u8; 3] = [9, 18, 38];

/// Generates a random scalar for a dtype.
/// Extensions generate a random storage scalar. If that's undesirable, pass a
/// function to ext_generators.
pub fn random_scalar(
    u: &mut Unstructured,
    dtype: &DType,
    ext_generators: &[ExtScalarGen],
) -> Result<Scalar> {
    // For nullable types, return null ~25% of the time. This is just to make sure we don't generate
    // too few nulls.
    if dtype.is_nullable() && u.ratio(1, 4)? {
        return Ok(Scalar::null(dtype.clone()));
    }

    Ok(match dtype {
        DType::Null => Scalar::null(dtype.clone()),
        DType::Bool(_) => Scalar::try_new(dtype.clone(), Some(ScalarValue::Bool(u.arbitrary()?)))
            .vortex_expect("unable to construct random `Scalar`_"),
        DType::Primitive(p, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Primitive(random_pvalue(u, p)?)),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::Decimal(decimal_type, _) => {
            Scalar::try_new(dtype.clone(), Some(random_decimal(u, decimal_type)?))
                .vortex_expect("unable to construct random `Scalar`_")
        }
        DType::Utf8(_) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Utf8(BufferString::from(
                u.arbitrary::<String>()?,
            ))),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::Binary(_) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Binary(ByteBuffer::from(
                u.arbitrary::<Vec<u8>>()?,
            ))),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::FixedSizeBinary(size, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Binary(ByteBuffer::from(
                u.bytes(*size as usize)?.to_vec(),
            ))),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::List(edt, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Tuple(
                iter::from_fn(|| {
                    // Generate elements with 1/4 probability.
                    u.arbitrary()
                        .unwrap_or(false)
                        .then(|| random_scalar(u, edt, ext_generators).map(|s| s.into_value()))
                })
                .collect::<Result<Vec<_>>>()?,
            )),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::FixedSizeList(edt, size, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Tuple(
                (0..*size)
                    .map(|_| random_scalar(u, edt, ext_generators).map(|s| s.into_value()))
                    .collect::<Result<Vec<_>>>()?,
            )),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::Map(map, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Tuple(
                iter::from_fn(|| {
                    u.arbitrary().unwrap_or(false).then(|| {
                        let key = random_scalar(u, &map.key_dtype(), ext_generators)?;
                        let value = random_scalar(u, &map.value_dtype(), ext_generators)?;
                        Ok(Some(ScalarValue::Tuple(vec![
                            key.into_value(),
                            value.into_value(),
                        ])))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            )),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::Struct(sdt, _) => Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Tuple(
                sdt.fields()
                    .map(|d| random_scalar(u, &d, ext_generators).map(|s| s.into_value()))
                    .collect::<Result<Vec<_>>>()?,
            )),
        )
        .vortex_expect("unable to construct random `Scalar`_"),
        DType::Union(variants, nullability) => {
            let child_index = u.choose_index(variants.len())?;

            let child_dtype = variants
                .variant_by_index(child_index)
                .vortex_expect("chosen union child index must be valid");
            let child = random_scalar(u, &child_dtype, ext_generators)?;

            Scalar::union(
                variants.clone(),
                variants.child_index_to_tag(child_index),
                child,
                *nullability,
            )
            .vortex_expect("generated union scalar must be valid")
        }
        DType::Variant(_) => {
            let value = random_variant(u, VARIANT_DEPTH)?;
            let value = ScalarValue::Variant(Box::new(value));
            Scalar::try_new(dtype.clone(), Some(value)).vortex_expect("scalar")
        }
        DType::Extension(ext_dtype) => {
            let ext_id = ext_dtype.id();
            if let Some((_, generator)) = ext_generators.iter().find(|(id, _)| id == ext_id) {
                return generator(u, ext_dtype);
            };
            let storage_dtype = ext_dtype.storage_dtype();
            let storage_scalar = random_scalar(u, storage_dtype, ext_generators)?;
            Scalar::try_extension_ref(ext_dtype.clone(), storage_scalar)
                .map_err(|_| IncorrectFormat)?
        }
    })
}

fn random_variant(u: &mut Unstructured, depth: usize) -> Result<Scalar> {
    let nn = Nullability::NonNullable;
    let kinds = if depth == 0 { 5 } else { 7 };
    match u.int_in_range(0..=kinds)? {
        0 => return Ok(Scalar::null(DType::Null)),
        1 => return Ok(Scalar::bool(u.arbitrary()?, nn)),
        2 => {
            let ptype = *u.choose(&VARIANT_PTYPES)?;
            let value = random_pvalue(u, &ptype)?;
            return Ok(Scalar::primitive_value(value, ptype, nn));
        }
        3 => {
            let precision = *u.choose(&VARIANT_DECIMAL_PRECISIONS)?;
            let scale = u.int_in_range(0..=precision as i8)?;
            let dtype = DecimalDType::new(precision, scale);
            let value = random_decimal(u, &dtype)?;
            let dtype = DType::Decimal(dtype, nn);
            return Ok(Scalar::try_new(dtype, Some(value)).vortex_expect("scalar"));
        }
        4 => return Ok(Scalar::utf8(u.arbitrary::<String>()?, nn)),
        5 => return Ok(Scalar::binary(u.arbitrary::<Vec<u8>>()?, nn)),
        6 => {
            let count = u.int_in_range(0..=VARIANT_MAX_CHILDREN)?;
            let children = (0..count)
                .map(|_| random_variant(u, depth - 1).map(Scalar::variant))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Scalar::list(DType::Variant(nn), children, nn));
        }
        _ => {}
    }

    let children = u.int_in_range(0..=VARIANT_MAX_CHILDREN)?;
    let mut names = Vec::with_capacity(children);
    let mut values = Vec::with_capacity(children);
    for _ in 0..children {
        let name = if u.ratio(1, 8)? {
            String::new()
        } else {
            u.arbitrary()?
        };
        let name = FieldName::from(name);
        if names.contains(&name) {
            continue;
        }
        let value = random_variant(u, depth - 1)?;
        let value = ScalarValue::Variant(Box::new(value));
        names.push(name);
        values.push(Some(value));
    }
    let dtypes = vec![DType::Variant(nn); names.len()];
    let fields = StructFields::new(FieldNames::from(names), dtypes);
    let dtype = DType::Struct(fields, nn);
    let value = ScalarValue::Tuple(values);
    return Ok(Scalar::try_new(dtype, Some(value)).vortex_expect("scalar"));
}

/// Generates an arbitrary [`PValue`] for the given [`PType`].
fn random_pvalue(u: &mut Unstructured, ptype: &PType) -> Result<PValue> {
    Ok(match ptype {
        PType::U8 => PValue::U8(u.arbitrary()?),
        PType::U16 => PValue::U16(u.arbitrary()?),
        PType::U32 => PValue::U32(u.arbitrary()?),
        PType::U64 => PValue::U64(u.arbitrary()?),
        PType::I8 => PValue::I8(u.arbitrary()?),
        PType::I16 => PValue::I16(u.arbitrary()?),
        PType::I32 => PValue::I32(u.arbitrary()?),
        PType::I64 => PValue::I64(u.arbitrary()?),
        PType::F16 => PValue::F16(f16::from_bits(u.arbitrary()?)),
        PType::F32 => PValue::F32(u.arbitrary()?),
        PType::F64 => PValue::F64(u.arbitrary()?),
    })
}

/// Generates an arbitrary decimal scalar confined to the given bounds of precision and scale.
///
/// # Errors
///
/// Returns an error if the underlying arbitrary generation fails.
pub fn random_decimal(u: &mut Unstructured, decimal_type: &DecimalDType) -> Result<ScalarValue> {
    let precision = decimal_type.precision();
    let value = match_each_decimal_value_type!(decimal_type.canonical_values_type(), |D| {
        DecimalValue::from(u.int_in_range(
            D::MIN_BY_PRECISION[precision as usize]..=D::MAX_BY_PRECISION[precision as usize],
        )?)
    });

    Ok(ScalarValue::Decimal(value))
}
