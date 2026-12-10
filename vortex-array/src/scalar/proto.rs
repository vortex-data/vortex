// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Protobuf serialization and deserialization for scalars.

use num_traits::ToBytes;
use num_traits::ToPrimitive;
use prost::Message;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::ArrayContext;
use crate::dtype::DType;
use crate::dtype::PType;
use crate::dtype::half::f16;
use crate::dtype::i256;
use crate::dtype::session::DTypeSessionExt;
use crate::proto::scalar as pb;
use crate::proto::scalar::ListValue;
use crate::proto::scalar::UnionValue as PbUnionValue;
use crate::proto::scalar::scalar_value::Kind;
use crate::scalar::DecimalValue;
use crate::scalar::PValue;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::UnionValue;

////////////////////////////////////////////////////////////////////////////////////////////////////
// Serialize INTO proto.
////////////////////////////////////////////////////////////////////////////////////////////////////

impl From<&Scalar> for pb::Scalar {
    fn from(value: &Scalar) -> Self {
        value
            .to_proto()
            .vortex_expect("Failed to convert DType to proto")
    }
}

impl Scalar {
    /// Serializes this scalar into its [protobuf](pb::Scalar) representation.
    ///
    /// Prefer this over the infallible `From<&Scalar>` conversion wherever an error can be
    /// returned, since that conversion panics when the dtype cannot be serialized.
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cannot be serialized, for example when an extension dtype's
    /// metadata serializer fails.
    pub fn to_proto(&self) -> VortexResult<pb::Scalar> {
        Ok(pb::Scalar {
            dtype: Some(self.dtype().try_into()?),
            value: Some(Box::new(ScalarValue::to_proto(self.value()))),
        })
    }
}

impl ScalarValue {
    /// Ideally, we would not have this function and instead implement this `From` implementation:
    ///
    /// ```ignore
    /// impl From<Option<&ScalarValue>> for pb::ScalarValue { ... }
    /// ```
    ///
    /// However, we are not allowed to do this because of the Orphan rule (`Option` and
    /// `pb::ScalarValue` are not types defined in this crate). So we must make this a method on
    /// `vortex_array::scalar::ScalarValue` directly.
    pub fn to_proto(this: Option<&Self>) -> pb::ScalarValue {
        match this {
            None => pb::ScalarValue {
                kind: Some(Kind::NullValue(0)),
            },
            Some(this) => pb::ScalarValue::from(this),
        }
    }

    /// Serialize an optional [`ScalarValue`] to protobuf bytes (handles null values).
    pub fn to_proto_bytes<B: Default + bytes::BufMut>(value: Option<&ScalarValue>) -> B {
        let proto = Self::to_proto(value);
        let mut buf = B::default();
        proto
            .encode(&mut buf)
            .vortex_expect("Failed to encode scalar value");
        buf
    }

    /// Serialize an optional [`ScalarValue`] of `dtype` to protobuf, routing extension scalars
    /// through their registered [`ExtPlugin`](crate::dtype::extension::ExtPlugin) under `ctx`.
    pub fn to_proto_with_context(
        this: Option<&Self>,
        dtype: &DType,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<pb::ScalarValue> {
        let Some(value) = this else {
            return Ok(pb::ScalarValue {
                kind: Some(Kind::NullValue(0)),
            });
        };

        match dtype {
            DType::Extension(ext) => match session.dtypes().registry().get(&ext.id()) {
                Some(plugin) => {
                    let wire_value = plugin.serialize_scalar(ext, Some(value), ctx)?;
                    let wire_storage = plugin.serialize_storage_dtype(ext, ctx);
                    Self::to_proto_with_context(wire_value.as_ref(), &wire_storage, ctx, session)
                }
                None => Self::to_proto_with_context(Some(value), ext.storage_dtype(), ctx, session),
            },
            DType::List(element_dtype, _) | DType::FixedSizeList(element_dtype, ..) => {
                let ScalarValue::Tuple(elements) = value else {
                    return Ok(pb::ScalarValue::from(value));
                };
                let values = elements
                    .iter()
                    .map(|elem| {
                        Self::to_proto_with_context(elem.as_ref(), element_dtype, ctx, session)
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                Ok(pb::ScalarValue {
                    kind: Some(Kind::ListValue(ListValue { values })),
                })
            }
            DType::Struct(fields, _) => {
                let ScalarValue::Tuple(elements) = value else {
                    return Ok(pb::ScalarValue::from(value));
                };
                vortex_ensure_eq!(
                    elements.len(),
                    fields.nfields(),
                    "Struct scalar has the wrong number of fields"
                );
                let values = elements
                    .iter()
                    .zip(fields.fields())
                    .map(|(elem, field_dtype)| {
                        Self::to_proto_with_context(elem.as_ref(), &field_dtype, ctx, session)
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                Ok(pb::ScalarValue {
                    kind: Some(Kind::ListValue(ListValue { values })),
                })
            }
            DType::Map(map, _) => {
                let ScalarValue::Tuple(entries) = value else {
                    return Ok(pb::ScalarValue::from(value));
                };
                let entry_dtype = map.entries_dtype();
                let values = entries
                    .iter()
                    .map(|entry| {
                        Self::to_proto_with_context(entry.as_ref(), &entry_dtype, ctx, session)
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                Ok(pb::ScalarValue {
                    kind: Some(Kind::ListValue(ListValue { values })),
                })
            }
            DType::Union(variants, _) => {
                let ScalarValue::Union(union_val) = value else {
                    return Ok(pb::ScalarValue::from(value));
                };
                let type_id = union_val.type_id();
                let child_index = variants.tag_to_child_index(type_id).ok_or_else(|| {
                    vortex_err!(
                        "union type ID {type_id} is not present in {:?}",
                        variants.type_ids()
                    )
                })?;
                let child_dtype = variants
                    .variant_by_index(child_index)
                    .ok_or_else(|| vortex_err!("union child index {child_index} out of bounds"))?;
                let child_proto = Self::to_proto_with_context(
                    union_val.child_value(),
                    &child_dtype,
                    ctx,
                    session,
                )?;
                Ok(pb::ScalarValue {
                    kind: Some(Kind::UnionValue(Box::new(PbUnionValue {
                        type_id: u32::from(type_id),
                        value: Some(Box::new(child_proto)),
                    }))),
                })
            }
            _ => Ok(pb::ScalarValue::from(value)),
        }
    }

    /// Serialize an optional [`ScalarValue`] of `dtype` to protobuf bytes under `ctx`.
    pub fn to_proto_bytes_with_context<B: Default + bytes::BufMut>(
        value: Option<&ScalarValue>,
        dtype: &DType,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<B> {
        let proto = Self::to_proto_with_context(value, dtype, ctx, session)?;
        let mut buf = B::default();
        proto
            .encode(&mut buf)
            .vortex_expect("Failed to encode scalar value");
        Ok(buf)
    }
}

impl From<&ScalarValue> for pb::ScalarValue {
    fn from(value: &ScalarValue) -> Self {
        match value {
            ScalarValue::Bool(v) => pb::ScalarValue {
                kind: Some(Kind::BoolValue(*v)),
            },
            ScalarValue::Primitive(v) => pb::ScalarValue::from(v),
            ScalarValue::Decimal(v) => {
                let inner_value = match v {
                    DecimalValue::I8(v) => v.to_le_bytes().to_vec(),
                    DecimalValue::I16(v) => v.to_le_bytes().to_vec(),
                    DecimalValue::I32(v) => v.to_le_bytes().to_vec(),
                    DecimalValue::I64(v) => v.to_le_bytes().to_vec(),
                    DecimalValue::I128(v128) => v128.to_le_bytes().to_vec(),
                    DecimalValue::I256(v256) => v256.to_le_bytes().to_vec(),
                };

                pb::ScalarValue {
                    kind: Some(Kind::BytesValue(inner_value)),
                }
            }
            ScalarValue::Utf8(v) => pb::ScalarValue {
                kind: Some(Kind::StringValue(v.to_string())),
            },
            ScalarValue::Binary(v) => pb::ScalarValue {
                kind: Some(Kind::BytesValue(v.to_vec())),
            },
            ScalarValue::Tuple(v) => {
                let mut values = Vec::with_capacity(v.len());
                for elem in v.iter() {
                    values.push(ScalarValue::to_proto(elem.as_ref()));
                }
                pb::ScalarValue {
                    kind: Some(Kind::ListValue(ListValue { values })),
                }
            }
            ScalarValue::Union(v) => pb::ScalarValue {
                kind: Some(Kind::UnionValue(Box::new(PbUnionValue {
                    type_id: u32::from(v.type_id()),
                    value: Some(Box::new(ScalarValue::to_proto(v.child_value()))),
                }))),
            },
            ScalarValue::Variant(v) => pb::ScalarValue {
                kind: Some(Kind::VariantValue(Box::new(pb::Scalar::from(v.as_ref())))),
            },
        }
    }
}

impl From<&PValue> for pb::ScalarValue {
    fn from(value: &PValue) -> Self {
        match value {
            PValue::I8(v) => pb::ScalarValue {
                kind: Some(Kind::Int64Value(*v as i64)),
            },
            PValue::I16(v) => pb::ScalarValue {
                kind: Some(Kind::Int64Value(*v as i64)),
            },
            PValue::I32(v) => pb::ScalarValue {
                kind: Some(Kind::Int64Value(*v as i64)),
            },
            PValue::I64(v) => pb::ScalarValue {
                kind: Some(Kind::Int64Value(*v)),
            },
            PValue::U8(v) => pb::ScalarValue {
                kind: Some(Kind::Uint64Value(*v as u64)),
            },
            PValue::U16(v) => pb::ScalarValue {
                kind: Some(Kind::Uint64Value(*v as u64)),
            },
            PValue::U32(v) => pb::ScalarValue {
                kind: Some(Kind::Uint64Value(*v as u64)),
            },
            PValue::U64(v) => pb::ScalarValue {
                kind: Some(Kind::Uint64Value(*v)),
            },
            PValue::F16(v) => pb::ScalarValue {
                kind: Some(Kind::F16Value(v.to_bits() as u64)),
            },
            PValue::F32(v) => pb::ScalarValue {
                kind: Some(Kind::F32Value(*v)),
            },
            PValue::F64(v) => pb::ScalarValue {
                kind: Some(Kind::F64Value(*v)),
            },
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Serialize FROM proto.
////////////////////////////////////////////////////////////////////////////////////////////////////

impl Scalar {
    /// Creates a [`Scalar`] from a [protobuf `ScalarValue`](pb::ScalarValue) representation.
    ///
    /// Note that we need to provide a [`DType`] since protobuf serialization only supports 64-bit
    /// integers, and serializing _into_ protobuf loses that type information.
    ///
    /// # Errors
    ///
    /// Returns an error if type validation fails.
    pub fn from_proto_value(
        value: &pb::ScalarValue,
        dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let scalar_value = ScalarValue::from_proto(value, dtype, session)?;

        Scalar::try_new(dtype.clone(), scalar_value)
    }

    /// Creates a [`Scalar`] from its [protobuf](pb::Scalar) representation.
    ///
    /// # Errors
    ///
    /// Returns an error if the protobuf is missing required fields or if type validation fails.
    pub fn from_proto(value: &pb::Scalar, session: &VortexSession) -> VortexResult<Self> {
        let dtype = DType::from_proto(
            value
                .dtype
                .as_ref()
                .ok_or_else(|| vortex_err!("Scalar missing dtype"))?,
            session,
        )?;

        let pb_scalar_value: &pb::ScalarValue = value
            .value
            .as_ref()
            .ok_or_else(|| vortex_err!("Scalar missing value"))?;

        let value: Option<ScalarValue> = ScalarValue::from_proto(pb_scalar_value, &dtype, session)?;

        Scalar::try_new(dtype, value)
    }
}

impl ScalarValue {
    /// Deserialize a [`ScalarValue`] from protobuf bytes.
    ///
    /// Note that we need to provide a [`DType`] since protobuf serialization only supports 64-bit
    /// integers, and serializing _into_ protobuf loses that type information.
    ///
    /// # Errors
    ///
    /// Returns an error if decoding or type validation fails.
    pub fn from_proto_bytes(
        bytes: &[u8],
        dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Option<Self>> {
        let proto = pb::ScalarValue::decode(bytes)?;
        Self::from_proto(&proto, dtype, session)
    }

    /// Creates a [`ScalarValue`] from its [protobuf](pb::ScalarValue) representation.
    ///
    /// Note that we need to provide a [`DType`] since protobuf serialization only supports 64-bit
    /// integers, and serializing _into_ protobuf loses that type information.
    ///
    /// # Errors
    ///
    /// Returns an error if the protobuf value cannot be converted to the given [`DType`].
    pub fn from_proto(
        value: &pb::ScalarValue,
        dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Option<Self>> {
        if let DType::Extension(ext) = dtype {
            return match session.dtypes().registry().get(&ext.id()) {
                Some(plugin) => plugin.deserialize_scalar(ext, value, session),
                None => Self::from_proto(value, ext.storage_dtype(), session),
            };
        }

        let kind = value
            .kind
            .as_ref()
            .ok_or_else(|| vortex_err!("Scalar value missing kind"))?;

        Ok(match kind {
            Kind::NullValue(_) => None,
            Kind::BoolValue(v) => Some(bool_from_proto(*v, dtype)?),
            Kind::Int64Value(v) => Some(int64_from_proto(*v, dtype)?),
            Kind::Uint64Value(v) => Some(uint64_from_proto(*v, dtype)?),
            Kind::F16Value(v) => Some(f16_from_proto(*v, dtype)?),
            Kind::F32Value(v) => Some(f32_from_proto(*v, dtype)?),
            Kind::F64Value(v) => Some(f64_from_proto(*v, dtype)?),
            Kind::StringValue(s) => Some(string_from_proto(s, dtype)?),
            Kind::BytesValue(b) => Some(bytes_from_proto(b, dtype)?),
            Kind::ListValue(v) => Some(list_from_proto(v, dtype, session)?),
            Kind::UnionValue(v) => Some(union_from_proto(v, dtype, session)?),
            Kind::VariantValue(v) => match dtype {
                DType::Variant(_) => Some(ScalarValue::Variant(Box::new(Scalar::from_proto(
                    v, session,
                )?))),
                _ => vortex_bail!("expected non-Variant scalar proto for dtype {dtype}"),
            },
        })
    }
}

/// Deserialize a [`ScalarValue::Bool`] from a protobuf `BoolValue`.
fn bool_from_proto(v: bool, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        dtype.is_boolean(),
        "expected Bool dtype for BoolValue, got {dtype}"
    );

    Ok(ScalarValue::Bool(v))
}

/// Deserialize a [`ScalarValue::Primitive`] from a protobuf `Int64Value`.
///
/// Protobuf consolidates all signed integers into `i64`, so we narrow back to the original
/// type using the provided [`DType`].
fn int64_from_proto(v: i64, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        dtype.is_primitive(),
        "expected Primitive dtype for Int64Value, got {dtype}"
    );

    let pvalue = match dtype.as_ptype() {
        PType::I8 => v.to_i8().map(PValue::I8),
        PType::I16 => v.to_i16().map(PValue::I16),
        PType::I32 => v.to_i32().map(PValue::I32),
        PType::I64 => Some(PValue::I64(v)),
        // It was previously possible for unsigned types to get their stats serialised as signed,
        // so we allow casting back to unsigned for backwards compatibility.
        PType::U8 => v.to_u8().map(PValue::U8),
        PType::U16 => v.to_u16().map(PValue::U16),
        PType::U32 => v.to_u32().map(PValue::U32),
        PType::U64 => v.to_u64().map(PValue::U64),
        ftype @ (PType::F16 | PType::F32 | PType::F64) => vortex_bail!(
            "expected signed integer ptype for serialized Int64Value, got float {ftype}"
        ),
    }
    .ok_or_else(|| vortex_err!("Int64 value {v} out of range for dtype {dtype}"))?;

    Ok(ScalarValue::Primitive(pvalue))
}

/// Deserialize a [`ScalarValue::Primitive`] from a protobuf `Uint64Value`.
///
/// Protobuf consolidates all unsigned integers into `u64`, so we narrow back to the original
/// type using the provided [`DType`]. Also handles the backwards-compatible case where `f16`
/// values were serialized as `u64` (via `f16::to_bits() as u64`).
fn uint64_from_proto(v: u64, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        dtype.is_primitive(),
        "expected Primitive dtype for Uint64Value, got {dtype}"
    );

    let pvalue = match dtype.as_ptype() {
        PType::U8 => v.to_u8().map(PValue::U8),
        PType::U16 => v.to_u16().map(PValue::U16),
        PType::U32 => v.to_u32().map(PValue::U32),
        PType::U64 => Some(PValue::U64(v)),
        // It was previously possible for signed types to get their stats serialised as unsigned,
        // so we allow casting back to signed for backwards compatibility.
        PType::I8 => v.to_i8().map(PValue::I8),
        PType::I16 => v.to_i16().map(PValue::I16),
        PType::I32 => v.to_i32().map(PValue::I32),
        PType::I64 => v.to_i64().map(PValue::I64),
        // f16 values used to be serialized as u64, so we need to be able to read an f16 from a u64.
        PType::F16 => v.to_u16().map(f16::from_bits).map(PValue::F16),
        ftype @ (PType::F32 | PType::F64) => {
            vortex_bail!("expected unsigned integer ptype for serialized Uint64Value, got {ftype}")
        }
    }
    .ok_or_else(|| vortex_err!("Uint64 value {v} out of range for dtype {dtype}"))?;

    Ok(ScalarValue::Primitive(pvalue))
}

/// Deserialize a [`ScalarValue::Primitive`] from a protobuf `F16Value`.
fn f16_from_proto(v: u64, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        matches!(dtype, DType::Primitive(PType::F16, _)),
        "expected F16 dtype for F16Value, got {dtype}"
    );

    let bits = u16::try_from(v)
        .map_err(|_| vortex_err!("f16 bitwise representation has more than 16 bits: {v}"))?;

    Ok(ScalarValue::Primitive(PValue::F16(f16::from_bits(bits))))
}

/// Deserialize a [`ScalarValue::Primitive`] from a protobuf `F32Value`.
fn f32_from_proto(v: f32, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        matches!(dtype, DType::Primitive(PType::F32, _)),
        "expected F32 dtype for F32Value, got {dtype}"
    );

    Ok(ScalarValue::Primitive(PValue::F32(v)))
}

/// Deserialize a [`ScalarValue::Primitive`] from a protobuf `F64Value`.
fn f64_from_proto(v: f64, dtype: &DType) -> VortexResult<ScalarValue> {
    vortex_ensure!(
        matches!(dtype, DType::Primitive(PType::F64, _)),
        "expected F64 dtype for F64Value, got {dtype}"
    );

    Ok(ScalarValue::Primitive(PValue::F64(v)))
}

/// Deserialize a [`ScalarValue::Utf8`] or [`ScalarValue::Binary`] from a protobuf
/// `StringValue`.
fn string_from_proto(s: &str, dtype: &DType) -> VortexResult<ScalarValue> {
    match dtype {
        DType::Utf8(_) => Ok(ScalarValue::Utf8(BufferString::from(s))),
        DType::Binary(_) => Ok(ScalarValue::Binary(ByteBuffer::copy_from(s.as_bytes()))),
        _ => vortex_bail!("expected Utf8 or Binary dtype for StringValue, got {dtype}"),
    }
}

/// Deserialize a [`ScalarValue`] from a protobuf bytes and a `DType`.
///
/// Handles [`Utf8`](ScalarValue::Utf8), [`Binary`](ScalarValue::Binary), and
/// [`Decimal`](ScalarValue::Decimal) dtypes.
fn bytes_from_proto(bytes: &[u8], dtype: &DType) -> VortexResult<ScalarValue> {
    match dtype {
        DType::Utf8(_) => Ok(ScalarValue::Utf8(BufferString::try_from(bytes)?)),
        DType::Binary(_) | DType::FixedSizeBinary(..) => {
            Ok(ScalarValue::Binary(ByteBuffer::copy_from(bytes)))
        }
        // TODO(connor): This is incorrect, we need to verify this matches the inner decimal_dtype.
        DType::Decimal(..) => Ok(ScalarValue::Decimal(match bytes.len() {
            1 => DecimalValue::I8(bytes[0] as i8),
            2 => DecimalValue::I16(i16::from_le_bytes(
                bytes
                    .try_into()
                    .ok()
                    .vortex_expect("Buffer has invalid number of bytes"),
            )),
            4 => DecimalValue::I32(i32::from_le_bytes(
                bytes
                    .try_into()
                    .ok()
                    .vortex_expect("Buffer has invalid number of bytes"),
            )),
            8 => DecimalValue::I64(i64::from_le_bytes(
                bytes
                    .try_into()
                    .ok()
                    .vortex_expect("Buffer has invalid number of bytes"),
            )),
            16 => DecimalValue::I128(i128::from_le_bytes(
                bytes
                    .try_into()
                    .ok()
                    .vortex_expect("Buffer has invalid number of bytes"),
            )),
            32 => DecimalValue::I256(i256::from_le_bytes(
                bytes
                    .try_into()
                    .ok()
                    .vortex_expect("Buffer has invalid number of bytes"),
            )),
            l => vortex_bail!("invalid decimal byte length: {l}"),
        })),
        _ => vortex_bail!("expected Utf8, Binary, or Decimal dtype for BytesValue, got {dtype}"),
    }
}

/// Deserialize a [`ScalarValue::Tuple`] from a protobuf `ListValue`.
fn list_from_proto(
    v: &ListValue,
    dtype: &DType,
    session: &VortexSession,
) -> VortexResult<ScalarValue> {
    let values = match dtype {
        DType::List(element_dtype, _) | DType::FixedSizeList(element_dtype, ..) => v
            .values
            .iter()
            .map(|elem| ScalarValue::from_proto(elem, element_dtype.as_ref(), session))
            .collect::<VortexResult<Vec<_>>>()?,
        DType::Struct(fields, _) => {
            vortex_ensure_eq!(
                v.values.len(),
                fields.nfields(),
                "ListValue has the wrong number of struct fields"
            );

            v.values
                .iter()
                .zip(fields.fields())
                .map(|(value, field_dtype)| ScalarValue::from_proto(value, &field_dtype, session))
                .collect::<VortexResult<Vec<_>>>()?
        }
        DType::Map(map, _) => {
            let entry_dtype = map.entries_dtype();
            v.values
                .iter()
                .map(|entry| ScalarValue::from_proto(entry, &entry_dtype, session))
                .collect::<VortexResult<Vec<_>>>()?
        }
        _ => vortex_bail!("expected a tuple-backed dtype for ListValue, got {dtype}"),
    };
    Ok(ScalarValue::Tuple(values))
}

/// Deserialize a present union scalar value.
fn union_from_proto(
    value: &PbUnionValue,
    dtype: &DType,
    session: &VortexSession,
) -> VortexResult<ScalarValue> {
    let DType::Union(variants, _) = dtype else {
        vortex_bail!("expected Union dtype for UnionValue, got {dtype}");
    };

    let type_id = u8::try_from(value.type_id)
        .map_err(|_| vortex_err!("union type ID {} is outside the u8 range", value.type_id))?;

    let child_index = variants.tag_to_child_index(type_id).ok_or_else(|| {
        vortex_err!(
            "union type ID {type_id} is not present in {:?}",
            variants.type_ids()
        )
    })?;

    let child_dtype = variants
        .variant_by_index(child_index)
        .ok_or_else(|| vortex_err!("union type ID {type_id} resolved out of bounds"))?;

    let child_proto = value
        .value
        .as_deref()
        .ok_or_else(|| vortex_err!("UnionValue missing child value"))?;

    let child_value = ScalarValue::from_proto(child_proto, &child_dtype, session)?;
    Scalar::validate(&child_dtype, child_value.as_ref()).map_err(|error| {
        error.with_context(format!(
            "union type ID {type_id} has invalid child for dtype {child_dtype}"
        ))
    })?;

    Ok(ScalarValue::Union(UnionValue::new(type_id, child_value)))
}

#[cfg(test)]
mod tests {
    use std::f32;
    use std::f64;
    use std::sync::Arc;

    use vortex_buffer::BufferString;
    use vortex_error::vortex_panic;
    use vortex_session::VortexSession;

    use super::*;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtDType;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ExtVTable;
    use crate::dtype::half::f16;
    use crate::proto::scalar as pb;
    use crate::scalar::DecimalValue;
    use crate::scalar::Scalar;
    use crate::scalar::ScalarValue;
    use crate::scalar_fn::ScalarFnVTable;
    use crate::scalar_fn::builtin::literal::Literal;

    fn session() -> VortexSession {
        VortexSession::empty()
    }

    fn round_trip(scalar: Scalar) {
        let decoded = Scalar::from_proto(&pb::Scalar::from(&scalar), &session()).unwrap();
        assert_eq!(decoded.dtype(), scalar.dtype());
        assert_eq!(decoded, scalar);
    }

    #[test]
    fn test_null() {
        round_trip(Scalar::null(DType::Null));
    }

    #[test]
    fn test_bool() {
        round_trip(Scalar::new(
            DType::Bool(Nullability::Nullable),
            Some(ScalarValue::Bool(true)),
        ));
    }

    #[test]
    fn test_primitive() {
        round_trip(Scalar::new(
            DType::Primitive(PType::I32, Nullability::Nullable),
            Some(ScalarValue::Primitive(42i32.into())),
        ));
    }

    #[test]
    fn test_buffer() {
        round_trip(Scalar::new(
            DType::Binary(Nullability::Nullable),
            Some(ScalarValue::Binary(vec![1, 2, 3].into())),
        ));
    }

    #[test]
    fn test_buffer_string() {
        round_trip(Scalar::new(
            DType::Utf8(Nullability::Nullable),
            Some(ScalarValue::Utf8(BufferString::from("hello".to_string()))),
        ));
    }

    #[test]
    fn test_list() {
        round_trip(Scalar::new(
            DType::List(
                Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
                Nullability::Nullable,
            ),
            Some(ScalarValue::Tuple(vec![
                Some(ScalarValue::Primitive(42i32.into())),
                Some(ScalarValue::Primitive(43i32.into())),
            ])),
        ));
    }

    #[test]
    fn test_map() {
        let dtype = DType::map(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            true,
            Nullability::Nullable,
        )
        .unwrap();
        round_trip(
            Scalar::try_map(
                dtype.clone(),
                [
                    (
                        Scalar::primitive(1i32, Nullability::NonNullable),
                        Scalar::utf8("one", Nullability::Nullable),
                    ),
                    (
                        Scalar::primitive(2i32, Nullability::NonNullable),
                        Scalar::null(DType::Utf8(Nullability::Nullable)),
                    ),
                ],
            )
            .unwrap(),
        );
        round_trip(Scalar::null(dtype));
    }

    #[test]
    fn test_f16() {
        round_trip(Scalar::primitive(
            f16::from_f32(0.42),
            Nullability::Nullable,
        ));
    }

    #[test]
    fn test_i8() {
        round_trip(Scalar::new(
            DType::Primitive(PType::I8, Nullability::Nullable),
            Some(ScalarValue::Primitive(i8::MIN.into())),
        ));

        round_trip(Scalar::new(
            DType::Primitive(PType::I8, Nullability::Nullable),
            Some(ScalarValue::Primitive(0i8.into())),
        ));

        round_trip(Scalar::new(
            DType::Primitive(PType::I8, Nullability::Nullable),
            Some(ScalarValue::Primitive(i8::MAX.into())),
        ));
    }

    #[test]
    fn test_decimal_i32_roundtrip() {
        // A typical decimal with moderate precision and scale.
        round_trip(Scalar::decimal(
            DecimalValue::I32(123_456),
            DecimalDType::new(10, 2),
            Nullability::NonNullable,
        ));
    }

    #[test]
    fn test_decimal_i128_roundtrip() {
        // A large decimal value that requires i128 storage.
        round_trip(Scalar::decimal(
            DecimalValue::I128(99_999_999_999_999_999_999),
            DecimalDType::new(38, 6),
            Nullability::Nullable,
        ));
    }

    #[test]
    fn test_decimal_null_roundtrip() {
        round_trip(Scalar::null(DType::Decimal(
            DecimalDType::new(10, 2),
            Nullability::Nullable,
        )));
    }

    #[test]
    fn test_scalar_value_serde_roundtrip_binary() {
        round_trip(Scalar::binary(
            ByteBuffer::copy_from(b"hello"),
            Nullability::NonNullable,
        ));
    }

    #[test]
    fn test_scalar_value_serde_roundtrip_utf8() {
        round_trip(Scalar::utf8("hello", Nullability::NonNullable));
    }

    #[test]
    fn test_variant_scalar_roundtrip() {
        let nums = Scalar::list(
            Arc::new(DType::Variant(Nullability::NonNullable)),
            vec![
                Scalar::variant(Scalar::primitive(-7_i16, Nullability::NonNullable)),
                Scalar::variant(Scalar::primitive(42_u32, Nullability::NonNullable)),
                Scalar::variant(Scalar::decimal(
                    DecimalValue::I128(123_456_789),
                    DecimalDType::new(18, 0),
                    Nullability::NonNullable,
                )),
            ],
            Nullability::NonNullable,
        );

        let nested = Scalar::list(
            Arc::new(DType::Variant(Nullability::NonNullable)),
            vec![
                Scalar::variant(Scalar::from(true)),
                Scalar::variant(nums),
                Scalar::variant(Scalar::binary(
                    ByteBuffer::copy_from(b"abc"),
                    Nullability::NonNullable,
                )),
                Scalar::variant(Scalar::null(DType::Null)),
            ],
            Nullability::NonNullable,
        );

        round_trip(Scalar::variant(nested));
    }

    #[test]
    fn test_variant_scalar_proto_preserves_scalar_null_vs_variant_null() {
        let scalar_null = Scalar::null(DType::Variant(Nullability::Nullable));
        let variant_null = Scalar::variant(Scalar::null(DType::Null));

        let scalar_null_pb = pb::Scalar::from(&scalar_null);
        let variant_null_pb = pb::Scalar::from(&variant_null);

        assert_ne!(scalar_null_pb, variant_null_pb);
        assert_eq!(
            Scalar::from_proto(&scalar_null_pb, &session()).unwrap(),
            scalar_null,
        );
        assert_eq!(
            Scalar::from_proto(&variant_null_pb, &session()).unwrap(),
            variant_null,
        );
    }

    #[test]
    fn test_union_scalar_roundtrip() -> VortexResult<()> {
        let variants = UnionVariants::try_new(
            ["int", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::Nullable),
                DType::Utf8(Nullability::NonNullable),
            ],
            vec![5, 9],
        )?;

        round_trip(Scalar::union(
            variants.clone(),
            5,
            Scalar::primitive(42_i32, Nullability::Nullable),
            Nullability::Nullable,
        )?);

        let inner_null = Scalar::union(
            variants.clone(),
            5,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Nullability::Nullable,
        )?;
        let inner_null_proto = pb::Scalar::from(&inner_null);

        assert!(matches!(
            inner_null_proto
                .value
                .as_deref()
                .and_then(|value| value.kind.as_ref()),
            Some(Kind::UnionValue(union_value))
                if matches!(
                    union_value
                        .value
                        .as_deref()
                        .and_then(|value| value.kind.as_ref()),
                    Some(Kind::NullValue(_))
                )
        ));
        let outer_null = Scalar::null(DType::Union(variants, Nullability::Nullable));
        let outer_null_proto = pb::Scalar::from(&outer_null);
        assert!(matches!(
            outer_null_proto
                .value
                .as_deref()
                .and_then(|value| value.kind.as_ref()),
            Some(Kind::NullValue(_))
        ));

        assert_ne!(inner_null_proto, outer_null_proto);
        round_trip(inner_null);
        round_trip(outer_null);

        let struct_dtype = DType::struct_(
            [
                (
                    "number",
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                ),
                ("label", DType::Utf8(Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let struct_scalar = Scalar::struct_(
            struct_dtype.clone(),
            [
                Scalar::primitive(42_i32, Nullability::NonNullable),
                Scalar::utf8("answer", Nullability::Nullable),
            ],
        );
        let struct_variants =
            UnionVariants::try_new(["record"].into(), vec![struct_dtype], vec![13])?;
        round_trip(Scalar::union(
            struct_variants,
            13,
            struct_scalar,
            Nullability::NonNullable,
        )?);

        Ok(())
    }

    #[test]
    fn test_union_proto_rejects_malformed_values() -> VortexResult<()> {
        let variants = UnionVariants::try_new(
            ["int"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            vec![5],
        )?;
        let dtype = DType::Union(variants, Nullability::NonNullable);

        let unknown_tag = pb::ScalarValue {
            kind: Some(Kind::UnionValue(Box::new(PbUnionValue {
                type_id: 7,
                value: Some(Box::new(ScalarValue::to_proto(
                    Scalar::primitive(42_i32, Nullability::Nullable).value(),
                ))),
            }))),
        };

        assert!(ScalarValue::from_proto(&unknown_tag, &dtype, &session()).is_err());

        let missing_child = pb::ScalarValue {
            kind: Some(Kind::UnionValue(Box::new(PbUnionValue {
                type_id: 5,
                value: None,
            }))),
        };

        let err = ScalarValue::from_proto(&missing_child, &dtype, &session())
            .unwrap_err()
            .to_string();
        assert!(err.contains("UnionValue missing child value"), "{err}");

        let wrong_child_value = pb::ScalarValue {
            kind: Some(Kind::UnionValue(Box::new(PbUnionValue {
                type_id: 5,
                value: Some(Box::new(ScalarValue::to_proto(
                    Scalar::utf8("wrong", Nullability::NonNullable).value(),
                ))),
            }))),
        };

        let err = ScalarValue::from_proto(&wrong_child_value, &dtype, &session())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("expected Utf8 or Binary dtype for StringValue, got i32?"),
            "{err}"
        );

        Ok(())
    }

    #[test]
    fn test_backcompat_f16_serialized_as_u64() {
        // Backwards compatibility test for the legacy f16 serialization format.
        //
        // Previously, f16 ScalarValues were serialized as `Uint64Value(v.to_bits() as u64)` because
        // the proto schema only had 64-bit integer types, and f16's underlying representation is
        // u16 which got widened to u64.
        //
        // The current implementation uses a dedicated `F16Value` proto field, but we must still be
        // able to deserialize the old format. This test verifies that:
        //
        // 1. A `Uint64Value` containing f16 bits can be read as a U64 primitive (the raw bits).
        // 2. When wrapped in a Scalar with F16 dtype, the value is correctly interpreted as f16.
        //
        // This ensures data written with the old serialization format remains readable.

        // Simulate the old serialization: f16(0.42) stored as Uint64Value with its bit pattern.
        let f16_value = f16::from_f32(0.42);
        let f16_bits_as_u64 = f16_value.to_bits() as u64; // 14008

        let pb_scalar_value = pb::ScalarValue {
            kind: Some(Kind::Uint64Value(f16_bits_as_u64)),
        };

        // Step 1: Verify the normal U64 scalar.
        let scalar_value = ScalarValue::from_proto(
            &pb_scalar_value,
            &DType::Primitive(PType::U64, Nullability::NonNullable),
            &session(),
        )
        .unwrap();
        assert_eq!(
            scalar_value.as_ref().map(|v| v.as_primitive()),
            Some(&PValue::U64(14008u64)),
        );

        // Step 2: Verify that when we use F16 dtype, the Uint64Value is correctly interpreted.
        let scalar_value_f16 = ScalarValue::from_proto(
            &pb_scalar_value,
            &DType::Primitive(PType::F16, Nullability::Nullable),
            &session(),
        )
        .unwrap();

        let scalar = Scalar::new(
            DType::Primitive(PType::F16, Nullability::Nullable),
            scalar_value_f16,
        );

        assert_eq!(
            scalar.as_primitive().pvalue().unwrap(),
            PValue::F16(f16::from_f32(0.42)),
            "Uint64Value should be correctly interpreted as f16 when dtype is F16"
        );
    }

    #[test]
    fn test_scalar_value_direct_roundtrip_f16() {
        // Test that ScalarValue with f16 roundtrips correctly without going through Scalar.
        let f16_values = vec![
            f16::from_f32(0.0),
            f16::from_f32(1.0),
            f16::from_f32(-1.0),
            f16::from_f32(0.42),
            f16::from_f32(5.722046e-6),
            f16::from_f32(f32::consts::PI),
            f16::INFINITY,
            f16::NEG_INFINITY,
            f16::NAN,
        ];

        for f16_val in f16_values {
            let scalar_value = ScalarValue::Primitive(PValue::F16(f16_val));
            let pb_value = ScalarValue::to_proto(Some(&scalar_value));
            let read_back = ScalarValue::from_proto(
                &pb_value,
                &DType::Primitive(PType::F16, Nullability::NonNullable),
                &session(),
            )
            .unwrap();

            match (&scalar_value, read_back.as_ref()) {
                (
                    ScalarValue::Primitive(PValue::F16(original)),
                    Some(ScalarValue::Primitive(PValue::F16(roundtripped))),
                ) => {
                    if original.is_nan() && roundtripped.is_nan() {
                        // NaN values are equal for our purposes.
                        continue;
                    }
                    assert_eq!(
                        original, roundtripped,
                        "F16 value {original:?} did not roundtrip correctly"
                    );
                }
                _ => {
                    vortex_panic!(
                        "Expected f16 primitive values, got {scalar_value:?} and {read_back:?}"
                    )
                }
            }
        }
    }

    #[test]
    fn test_scalar_value_direct_roundtrip_preserves_values() {
        // Test that ScalarValue roundtripping preserves values (but not necessarily exact types).
        // Note: Proto encoding consolidates integer types (u8/u16/u32 → u64, i8/i16/i32 → i64).

        // Test cases that should roundtrip exactly.
        let exact_roundtrip_cases: Vec<(&str, Option<ScalarValue>, DType)> = vec![
            ("null", None, DType::Null),
            (
                "bool_true",
                Some(ScalarValue::Bool(true)),
                DType::Bool(Nullability::Nullable),
            ),
            (
                "bool_false",
                Some(ScalarValue::Bool(false)),
                DType::Bool(Nullability::Nullable),
            ),
            (
                "u64",
                Some(ScalarValue::Primitive(PValue::U64(18446744073709551615))),
                DType::Primitive(PType::U64, Nullability::Nullable),
            ),
            (
                "i64",
                Some(ScalarValue::Primitive(PValue::I64(-9223372036854775808))),
                DType::Primitive(PType::I64, Nullability::Nullable),
            ),
            (
                "f32",
                Some(ScalarValue::Primitive(PValue::F32(f32::consts::E))),
                DType::Primitive(PType::F32, Nullability::Nullable),
            ),
            (
                "f64",
                Some(ScalarValue::Primitive(PValue::F64(f64::consts::PI))),
                DType::Primitive(PType::F64, Nullability::Nullable),
            ),
            (
                "string",
                Some(ScalarValue::Utf8(BufferString::from("test"))),
                DType::Utf8(Nullability::Nullable),
            ),
            (
                "bytes",
                Some(ScalarValue::Binary(vec![1, 2, 3, 4, 5].into())),
                DType::Binary(Nullability::Nullable),
            ),
        ];

        for (name, value, dtype) in exact_roundtrip_cases {
            let pb_value = ScalarValue::to_proto(value.as_ref());
            let read_back = ScalarValue::from_proto(&pb_value, &dtype, &session()).unwrap();

            let original_debug = format!("{value:?}");
            let roundtrip_debug = format!("{read_back:?}");
            assert_eq!(
                original_debug, roundtrip_debug,
                "ScalarValue {name} did not roundtrip exactly"
            );
        }

        // The wire format widens integers; decoding must restore their original widths.
        let unsigned_cases = vec![
            (
                "u8",
                ScalarValue::Primitive(PValue::U8(255)),
                DType::Primitive(PType::U8, Nullability::Nullable),
                255u64,
            ),
            (
                "u16",
                ScalarValue::Primitive(PValue::U16(65535)),
                DType::Primitive(PType::U16, Nullability::Nullable),
                65535u64,
            ),
            (
                "u32",
                ScalarValue::Primitive(PValue::U32(4294967295)),
                DType::Primitive(PType::U32, Nullability::Nullable),
                4294967295u64,
            ),
        ];

        for (name, value, dtype, expected) in unsigned_cases {
            let pb_value = ScalarValue::to_proto(Some(&value));
            let read_back = ScalarValue::from_proto(&pb_value, &dtype, &session()).unwrap();

            match read_back.as_ref() {
                Some(ScalarValue::Primitive(pv)) => {
                    assert_eq!(pv.ptype(), dtype.as_ptype(), "{name} primitive width");
                    let v = match pv {
                        PValue::U8(v) => *v as u64,
                        PValue::U16(v) => *v as u64,
                        PValue::U32(v) => *v as u64,
                        PValue::U64(v) => *v,
                        _ => {
                            vortex_panic!("Unexpected primitive type for {name}: {pv:?}")
                        }
                    };
                    assert_eq!(
                        v, expected,
                        "ScalarValue {name} value not preserved: expected {expected}, got {v}"
                    );
                }
                _ => {
                    vortex_panic!("Unexpected type after roundtrip for {name}: {read_back:?}")
                }
            }
        }

        // Signed integers must also recover their original widths.
        let signed_cases = vec![
            (
                "i8",
                ScalarValue::Primitive(PValue::I8(-128)),
                DType::Primitive(PType::I8, Nullability::Nullable),
                -128i64,
            ),
            (
                "i16",
                ScalarValue::Primitive(PValue::I16(-32768)),
                DType::Primitive(PType::I16, Nullability::Nullable),
                -32768i64,
            ),
            (
                "i32",
                ScalarValue::Primitive(PValue::I32(-2147483648)),
                DType::Primitive(PType::I32, Nullability::Nullable),
                -2147483648i64,
            ),
        ];

        for (name, value, dtype, expected) in signed_cases {
            let pb_value = ScalarValue::to_proto(Some(&value));
            let read_back = ScalarValue::from_proto(&pb_value, &dtype, &session()).unwrap();

            match read_back.as_ref() {
                Some(ScalarValue::Primitive(pv)) => {
                    assert_eq!(pv.ptype(), dtype.as_ptype(), "{name} primitive width");
                    let v = match pv {
                        PValue::I8(v) => *v as i64,
                        PValue::I16(v) => *v as i64,
                        PValue::I32(v) => *v as i64,
                        PValue::I64(v) => *v,
                        _ => {
                            vortex_panic!("Unexpected primitive type for {name}: {pv:?}")
                        }
                    };
                    assert_eq!(
                        v, expected,
                        "ScalarValue {name} value not preserved: expected {expected}, got {v}"
                    );
                }
                _ => {
                    vortex_panic!("Unexpected type after roundtrip for {name}: {read_back:?}")
                }
            }
        }
    }

    // Backwards compatibility: signed integer stats could previously be serialized as unsigned.
    // Therefore, we allow casting between signed and unsigned integers of the same bit width.
    #[test]
    fn test_backcompat_signed_integer_deserialized_as_unsigned() {
        let v = ScalarValue::Primitive(PValue::I64(0));
        assert_eq!(
            Scalar::from_proto_value(
                &pb::ScalarValue::from(&v),
                &DType::Primitive(PType::U64, Nullability::Nullable),
                &session()
            )
            .unwrap(),
            Scalar::primitive(0u64, Nullability::Nullable)
        );
    }

    // Backwards compatibility: unsigned integer stats could previously be serialized as signed.
    // Therefore, we allow casting between signed and unsigned integers of the same bit width.
    #[test]
    fn test_backcompat_unsigned_integer_deserialized_as_signed() {
        let v = ScalarValue::Primitive(PValue::U64(0));
        assert_eq!(
            Scalar::from_proto_value(
                &pb::ScalarValue::from(&v),
                &DType::Primitive(PType::I64, Nullability::Nullable),
                &session()
            )
            .unwrap(),
            Scalar::primitive(0i64, Nullability::Nullable)
        );
    }

    /// An extension type whose metadata serializer always fails, standing in for a plugin.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct FailingMetadata;

    impl ExtVTable for FailingMetadata {
        type Metadata = usize;
        type StoredMetadata = Self::Metadata;
        type NativeValue<'a> = &'a str;

        #[expect(clippy::disallowed_methods, reason = "test-only id")]
        fn id(&self) -> ExtId {
            ExtId::new("test.failing_metadata")
        }

        fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
            vortex_bail!("metadata serializer failed")
        }

        fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
            Ok(0)
        }

        fn metadata_from_storage(
            &self,
            stored_metadata: Self::StoredMetadata,
            _storage_dtype: &DType,
        ) -> VortexResult<Self::Metadata> {
            Ok(stored_metadata)
        }

        fn storage_dtype(_metadata: &Self::Metadata) -> DType {
            DType::Primitive(PType::I32, Nullability::NonNullable)
        }

        fn unpack_native<'a>(
            _ext_dtype: &'a ExtDType<Self>,
            _storage_value: &'a ScalarValue,
        ) -> VortexResult<Self::NativeValue<'a>> {
            Ok("")
        }
    }

    fn failing_metadata_scalar() -> Scalar {
        let ext_dtype = ExtDType::<FailingMetadata>::try_new(0, Nullability::NonNullable).unwrap();
        Scalar::new(
            DType::Extension(ext_dtype.erased()),
            Some(ScalarValue::Primitive(PValue::I32(1))),
        )
    }

    #[test]
    fn to_proto_propagates_extension_metadata_error() {
        let err = failing_metadata_scalar().to_proto().unwrap_err();
        assert!(
            err.to_string().contains("metadata serializer failed"),
            "{err}"
        );
    }

    #[test]
    fn literal_serializer_propagates_extension_metadata_error() {
        let err = Literal.serialize(&failing_metadata_scalar()).unwrap_err();
        assert!(
            err.to_string().contains("metadata serializer failed"),
            "{err}"
        );
    }
}
