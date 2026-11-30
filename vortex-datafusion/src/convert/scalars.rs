// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts scalar values between Vortex and DataFusion.
//!
//! A bare DataFusion scalar cannot carry extension metadata. Extensions without a dedicated
//! DataFusion scalar representation must cross a field-aware Arrow boundary instead.

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StructArray;
use arrow_schema::Field;
use arrow_schema::Fields;
use datafusion_common::ScalarValue;
use vortex::array::VortexSessionExecute;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::NativeDecimalType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::half::f16;
use vortex::dtype::i256;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex::extension::datetime::AnyTemporal;
use vortex::extension::datetime::TemporalMetadata;
use vortex::extension::datetime::TimeUnit;
use vortex::scalar::DecimalValue;
use vortex::scalar::Scalar;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;

use crate::convert::TryToDataFusion;

impl TryToDataFusion<ScalarValue> for Scalar {
    fn try_to_df(&self) -> VortexResult<ScalarValue> {
        Ok(match self.dtype() {
            DType::FixedSizeBinary(..) => vortex_bail!("FixedSizeBinary is not supported yet"),
            DType::Null => ScalarValue::Null,
            DType::Bool(_) => ScalarValue::Boolean(self.as_bool().value()),
            DType::Primitive(ptype, _) => {
                let pscalar = self.as_primitive();
                match ptype {
                    PType::U8 => ScalarValue::UInt8(pscalar.typed_value::<u8>()),
                    PType::U16 => ScalarValue::UInt16(pscalar.typed_value::<u16>()),
                    PType::U32 => ScalarValue::UInt32(pscalar.typed_value::<u32>()),
                    PType::U64 => ScalarValue::UInt64(pscalar.typed_value::<u64>()),
                    PType::I8 => ScalarValue::Int8(pscalar.typed_value::<i8>()),
                    PType::I16 => ScalarValue::Int16(pscalar.typed_value::<i16>()),
                    PType::I32 => ScalarValue::Int32(pscalar.typed_value::<i32>()),
                    PType::I64 => ScalarValue::Int64(pscalar.typed_value::<i64>()),
                    PType::F16 => ScalarValue::Float16(pscalar.typed_value::<f16>()),
                    PType::F32 => ScalarValue::Float32(pscalar.typed_value::<f32>()),
                    PType::F64 => ScalarValue::Float64(pscalar.typed_value::<f64>()),
                }
            }
            DType::Decimal(decimal_type, _) => {
                let dscalar = self.as_decimal();
                let precision = decimal_type.precision();
                let scale = decimal_type.scale();

                if precision <= i32::MAX_PRECISION {
                    match dscalar.decimal_value() {
                        None => ScalarValue::Decimal32(None, precision, scale),
                        Some(value) => match value.cast::<i32>() {
                            Some(v32) => ScalarValue::Decimal32(Some(v32), precision, scale),
                            None => {
                                vortex_bail!(
                                    "invalid ScalarValue {value} for decimal with precision {precision}",
                                )
                            }
                        },
                    }
                } else if precision <= i64::MAX_PRECISION {
                    match dscalar.decimal_value() {
                        None => ScalarValue::Decimal64(None, precision, scale),
                        Some(value) => match value.cast::<i64>() {
                            Some(v64) => ScalarValue::Decimal64(Some(v64), precision, scale),
                            None => {
                                vortex_bail!(
                                    "invalid ScalarValue {value} for decimal with precision {precision}",
                                )
                            }
                        },
                    }
                } else if precision <= i128::MAX_PRECISION {
                    match dscalar.decimal_value() {
                        None => ScalarValue::Decimal128(None, precision, scale),
                        Some(value) => match value.cast::<i128>() {
                            Some(v128) => ScalarValue::Decimal128(Some(v128), precision, scale),
                            None => {
                                vortex_bail!(
                                    "invalid ScalarValue {value} for decimal with precision {precision}",
                                )
                            }
                        },
                    }
                } else {
                    match dscalar.decimal_value() {
                        None => ScalarValue::Decimal256(None, precision, scale),
                        Some(value) => match value.cast::<i256>() {
                            Some(v256) => {
                                ScalarValue::Decimal256(Some(v256.into()), precision, scale)
                            }
                            None => {
                                vortex_bail!(
                                    "invalid ScalarValue {value} for decimal with precision {precision}",
                                )
                            }
                        },
                    }
                }
            }
            // SAFETY: By construction Utf8 scalar values are utf8
            DType::Utf8(_) => ScalarValue::Utf8(self.as_utf8().value().cloned().map(|s| unsafe {
                String::from_utf8_unchecked(Vec::<u8>::from(s.into_inner().into_bytes()))
            })),
            DType::Binary(_) => ScalarValue::Binary(
                self.as_binary()
                    .value()
                    .cloned()
                    .map(|b| Vec::<u8>::from(b.into_bytes())),
            ),
            dtype @ DType::List(..) => vortex_bail!(
                "cannot convert Vortex scalar dtype {dtype} to DataFusion ScalarValue: unsupported scalar type"
            ),
            dtype @ DType::FixedSizeList(..) => vortex_bail!(
                "cannot convert Vortex scalar dtype {dtype} to DataFusion ScalarValue: unsupported scalar type"
            ),
            dtype @ DType::Map(..) => vortex_bail!(
                "cannot convert Vortex scalar dtype {dtype} to DataFusion ScalarValue: unsupported scalar type"
            ),
            DType::Struct(..) => struct_to_df(self)?,
            dtype @ DType::Union(..) => vortex_bail!(
                "cannot convert Vortex scalar dtype {dtype} to DataFusion ScalarValue: unsupported scalar type"
            ),
            DType::Variant(_) => {
                vortex_bail!("Variant scalars aren't supported with DF")
            }
            DType::Extension(ext) => {
                let Some(temporal) = ext.metadata_opt::<AnyTemporal>() else {
                    vortex_bail!(
                        "DataFusion ScalarValue requires a dedicated extension representation, got {}",
                        self.dtype()
                    );
                };

                // Temporal extension types in Vortex have dedicated DataFusion scalar types.
                let storage_scalar = self.as_extension().to_storage_scalar();
                let pv = storage_scalar.as_primitive();
                match temporal {
                    TemporalMetadata::Timestamp(unit, tz) => match unit {
                        TimeUnit::Nanoseconds => {
                            ScalarValue::TimestampNanosecond(pv.as_::<i64>(), tz.clone())
                        }
                        TimeUnit::Microseconds => {
                            ScalarValue::TimestampMicrosecond(pv.as_::<i64>(), tz.clone())
                        }
                        TimeUnit::Milliseconds => {
                            ScalarValue::TimestampMillisecond(pv.as_::<i64>(), tz.clone())
                        }
                        TimeUnit::Seconds => {
                            ScalarValue::TimestampSecond(pv.as_::<i64>(), tz.clone())
                        }
                        TimeUnit::Days => {
                            unreachable!("Unsupported TimeUnit {unit} for {}", ext.id())
                        }
                    },
                    TemporalMetadata::Date(unit) => match unit {
                        TimeUnit::Milliseconds => ScalarValue::Date64(pv.as_::<i64>()),
                        TimeUnit::Days => ScalarValue::Date32(pv.as_::<i32>()),
                        _ => unreachable!("Unsupported TimeUnit {unit} for {}", ext.id()),
                    },
                    TemporalMetadata::Time(unit) => match unit {
                        TimeUnit::Nanoseconds => ScalarValue::Time64Nanosecond(pv.as_::<i64>()),
                        TimeUnit::Microseconds => ScalarValue::Time64Microsecond(pv.as_::<i64>()),
                        TimeUnit::Milliseconds => ScalarValue::Time32Millisecond(pv.as_::<i32>()),
                        TimeUnit::Seconds => ScalarValue::Time32Second(pv.as_::<i32>()),
                        TimeUnit::Days => {
                            unreachable!("Unsupported TimeUnit {unit} for {}", ext.id())
                        }
                    },
                    TemporalMetadata::Duration(unit) => match unit {
                        TimeUnit::Nanoseconds => ScalarValue::DurationNanosecond(pv.as_::<i64>()),
                        TimeUnit::Microseconds => ScalarValue::DurationMicrosecond(pv.as_::<i64>()),
                        TimeUnit::Milliseconds => ScalarValue::DurationMillisecond(pv.as_::<i64>()),
                        TimeUnit::Seconds => ScalarValue::DurationSecond(pv.as_::<i64>()),
                        TimeUnit::Days => {
                            unreachable!("Unsupported TimeUnit {unit} for {}", ext.id())
                        }
                    },
                }
            }
        })
    }
}

/// Converts a DataFusion [`ScalarValue`] to a Vortex [`Scalar`], resolving Arrow types through
/// `session`'s [`ArrowSession`](vortex_arrow::ArrowSession).
pub fn scalar_from_df(value: &ScalarValue, session: &VortexSession) -> VortexResult<Scalar> {
    Ok(match value {
        ScalarValue::Null => Scalar::null(DType::Null),
        ScalarValue::Boolean(b) => b
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Bool(Nullability::Nullable))),
        ScalarValue::Float16(f) => f
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::F16, Nullability::Nullable))),
        ScalarValue::Float32(f) => f
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::F32, Nullability::Nullable))),
        ScalarValue::Float64(f) => f
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable))),
        ScalarValue::Int8(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::I8, Nullability::Nullable))),
        ScalarValue::Int16(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::I16, Nullability::Nullable))),
        ScalarValue::Int32(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable))),
        ScalarValue::Int64(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
        ScalarValue::UInt8(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::U8, Nullability::Nullable))),
        ScalarValue::UInt16(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::U16, Nullability::Nullable))),
        ScalarValue::UInt32(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::U32, Nullability::Nullable))),
        ScalarValue::UInt64(i) => i
            .map(Scalar::from)
            .unwrap_or_else(|| Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
        ScalarValue::Utf8(s) | ScalarValue::Utf8View(s) | ScalarValue::LargeUtf8(s) => s
            .as_ref()
            .map(|s| Scalar::from(s.as_str()))
            .unwrap_or_else(|| Scalar::null(DType::Utf8(Nullability::Nullable))),
        ScalarValue::Binary(b)
        | ScalarValue::BinaryView(b)
        | ScalarValue::LargeBinary(b)
        | ScalarValue::FixedSizeBinary(_, b) => b
            .as_ref()
            .map(|b| Scalar::binary(ByteBuffer::from(b.clone()), Nullability::Nullable))
            .unwrap_or_else(|| Scalar::null(DType::Binary(Nullability::Nullable))),
        ScalarValue::Date32(v)
        | ScalarValue::Time32Second(v)
        | ScalarValue::Time32Millisecond(v) => {
            let dtype = session
                .arrow()
                .from_arrow_datatype(&value.data_type(), Nullability::Nullable)?;
            Scalar::try_new(dtype, v.map(vortex::scalar::ScalarValue::from))?
        }
        ScalarValue::Date64(v)
        | ScalarValue::Time64Microsecond(v)
        | ScalarValue::Time64Nanosecond(v)
        | ScalarValue::TimestampSecond(v, _)
        | ScalarValue::TimestampMillisecond(v, _)
        | ScalarValue::TimestampMicrosecond(v, _)
        | ScalarValue::TimestampNanosecond(v, _)
        | ScalarValue::DurationSecond(v)
        | ScalarValue::DurationMillisecond(v)
        | ScalarValue::DurationMicrosecond(v)
        | ScalarValue::DurationNanosecond(v) => {
            let dtype = session
                .arrow()
                .from_arrow_datatype(&value.data_type(), Nullability::Nullable)?;
            Scalar::try_new(dtype, v.map(vortex::scalar::ScalarValue::from))?
        }
        ScalarValue::Decimal32(decimal, precision, scale) => {
            let decimal_dtype = DecimalDType::new(*precision, *scale);
            let nullable = Nullability::Nullable;
            if let Some(value) = decimal {
                Scalar::decimal(
                    DecimalValue::I32(*value),
                    decimal_dtype,
                    Nullability::Nullable,
                )
            } else {
                Scalar::null(DType::Decimal(decimal_dtype, nullable))
            }
        }
        ScalarValue::Decimal64(decimal, precision, scale) => {
            let decimal_dtype = DecimalDType::new(*precision, *scale);
            let nullable = Nullability::Nullable;
            if let Some(value) = decimal {
                Scalar::decimal(
                    DecimalValue::I64(*value),
                    decimal_dtype,
                    Nullability::Nullable,
                )
            } else {
                Scalar::null(DType::Decimal(decimal_dtype, nullable))
            }
        }
        ScalarValue::Decimal128(decimal, precision, scale) => {
            let decimal_dtype = DecimalDType::new(*precision, *scale);
            let nullable = Nullability::Nullable;
            if let Some(value) = decimal {
                Scalar::decimal(
                    DecimalValue::I128(*value),
                    decimal_dtype,
                    Nullability::Nullable,
                )
            } else {
                Scalar::null(DType::Decimal(decimal_dtype, nullable))
            }
        }
        ScalarValue::Decimal256(decimal, precision, scale) => {
            let decimal_dtype = DecimalDType::new(*precision, *scale);
            let nullable = Nullability::Nullable;
            if let Some(value) = decimal {
                Scalar::decimal(
                    DecimalValue::I256(i256::from_le_bytes(value.to_le_bytes())),
                    decimal_dtype,
                    Nullability::Nullable,
                )
            } else {
                Scalar::null(DType::Decimal(decimal_dtype, nullable))
            }
        }
        ScalarValue::Dictionary(_, v) => scalar_from_df(v.as_ref(), session)?,
        ScalarValue::Struct(array) => struct_from_df(array, session)?,
        ScalarValue::RunEndEncoded(_, _, v) => scalar_from_df(v.as_ref(), session)?,
        _ => vortex_bail!("Can't convert {value:?} value to a Vortex scalar"),
    })
}

/// Converts a Vortex struct scalar to a DataFusion `ScalarValue::Struct`.
fn struct_to_df(scalar: &Scalar) -> VortexResult<ScalarValue> {
    let scalar = scalar.as_struct();
    let struct_fields = scalar.struct_fields();
    let (fields, arrays): (Vec<Field>, Vec<_>) = struct_fields
        .names()
        .iter()
        .zip(struct_fields.fields())
        .enumerate()
        .map(|(idx, (name, field_dtype))| {
            let nullable = field_dtype.is_nullable();
            let child = if scalar.is_null() {
                Scalar::null(field_dtype)
            } else {
                scalar
                    .field_by_idx(idx)
                    .ok_or_else(|| vortex_err!("missing struct field {name}"))?
            };
            let array = child
                .try_to_df()?
                .to_array()
                .map_err(|e| vortex_err!("failed to build struct field array: {e}"))?;
            Ok((
                Field::new(name.as_ref(), array.data_type().clone(), nullable),
                array,
            ))
        })
        .collect::<VortexResult<Vec<_>>>()?
        .into_iter()
        .unzip();

    let fields = Fields::from(fields);
    let struct_array = if scalar.is_null() {
        StructArray::new_null(fields, 1)
    } else {
        StructArray::try_new(fields, arrays, None)
            .map_err(|e| vortex_err!("failed to build struct scalar array: {e}"))?
    };
    Ok(ScalarValue::Struct(Arc::new(struct_array)))
}

/// Converts a DataFusion `ScalarValue::Struct` (a one-row struct array) to a Vortex struct scalar.
///
/// The struct dtype comes from the Arrow `Fields`, so the children must be converted from those
/// same fields. Going through `ScalarValue` instead would drop each field's `ARROW:extension:name`
/// (and its declared nullability), yielding storage-typed children that
/// [`Scalar::struct_`] rejects against an extension-typed struct dtype.
fn struct_from_df(array: &StructArray, session: &VortexSession) -> VortexResult<Scalar> {
    let arrow = session.arrow();
    let dtype = arrow.from_arrow_datatype(array.data_type(), Nullability::Nullable)?;
    if array.is_null(0) {
        Ok(Scalar::null(dtype))
    } else {
        let mut ctx = session.create_execution_ctx();
        let children = array
            .columns()
            .iter()
            .zip(array.fields().iter())
            .map(|(column, field)| {
                arrow
                    .from_arrow_array(ArrowArrayRef::clone(column), field)
                    .and_then(|column| column.execute_scalar(0, &mut ctx))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(Scalar::struct_(dtype, children))
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::DataType;
    use datafusion_common::ScalarValue;
    use datafusion_common::arrow::datatypes::i256 as arrow_i256;
    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::array::EmptyMetadata;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::DType;
    use vortex::dtype::DecimalDType;
    use vortex::dtype::FieldNames;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::dtype::StructFields;
    use vortex::dtype::UnionVariants;
    use vortex::dtype::extension::ExtDType;
    use vortex::dtype::i256;
    use vortex::error::VortexExpect;
    use vortex::extension::datetime::Date;
    use vortex::extension::datetime::Time;
    use vortex::extension::datetime::Timestamp;
    use vortex::scalar::DecimalValue;
    use vortex::scalar::Scalar;
    use vortex_json::Json;

    use super::*;

    /// Test shim: convert with a default `VortexSession` passed explicitly.
    fn from_df(value: &ScalarValue) -> Scalar {
        scalar_from_df(value, &VortexSession::default())
            .vortex_expect("conversion should succeed in tests")
    }

    #[rstest]
    #[case::invalid_zone(ScalarValue::TimestampSecond(None, Some("Not/A/Timezone".into())))]
    #[case::extreme_time(ScalarValue::Time64Nanosecond(Some(i64::MIN)))]
    fn test_reject_invalid_temporal_scalar(#[case] value: ScalarValue) {
        assert!(scalar_from_df(&value, &VortexSession::default()).is_err());
    }

    #[test]
    fn test_accept_extreme_timestamp_scalar() -> VortexResult<()> {
        let expected = ScalarValue::TimestampSecond(Some(i64::MAX), None);
        let scalar = scalar_from_df(&expected, &VortexSession::default())?;

        assert_eq!(scalar.try_to_df()?, expected);

        Ok(())
    }

    #[test]
    fn test_reject_struct_with_invalid_timestamp_metadata() {
        let array =
            arrow_array::TimestampSecondArray::from(vec![0]).with_timezone("Not/A/Timezone");
        let field = Field::new("timestamp", array.data_type().clone(), false);
        let array = StructArray::new(vec![field].into(), vec![Arc::new(array)], None);

        assert!(
            scalar_from_df(
                &ScalarValue::Struct(Arc::new(array)),
                &VortexSession::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn test_scalars_to_datafusion() {
        let cases = [
            (Scalar::from(42u8), ScalarValue::UInt8(Some(42))),
            (
                Scalar::null(DType::Primitive(PType::U8, Nullability::Nullable)),
                ScalarValue::UInt8(None),
            ),
            (Scalar::from(1234u16), ScalarValue::UInt16(Some(1234))),
            (
                Scalar::null(DType::Primitive(PType::U16, Nullability::Nullable)),
                ScalarValue::UInt16(None),
            ),
            (Scalar::from(123456u32), ScalarValue::UInt32(Some(123456))),
            (
                Scalar::null(DType::Primitive(PType::U32, Nullability::Nullable)),
                ScalarValue::UInt32(None),
            ),
            (
                Scalar::from(12345678u64),
                ScalarValue::UInt64(Some(12345678)),
            ),
            (
                Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                ScalarValue::UInt64(None),
            ),
            (Scalar::from(-42i8), ScalarValue::Int8(Some(-42))),
            (
                Scalar::null(DType::Primitive(PType::I8, Nullability::Nullable)),
                ScalarValue::Int8(None),
            ),
            (Scalar::from(-1234i16), ScalarValue::Int16(Some(-1234))),
            (
                Scalar::null(DType::Primitive(PType::I16, Nullability::Nullable)),
                ScalarValue::Int16(None),
            ),
            (Scalar::from(-123456i32), ScalarValue::Int32(Some(-123456))),
            (
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                ScalarValue::Int32(None),
            ),
            (
                Scalar::from(-12345678i64),
                ScalarValue::Int64(Some(-12345678)),
            ),
            (
                Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                ScalarValue::Int64(None),
            ),
            (Scalar::from(1.5f32), ScalarValue::Float32(Some(1.5))),
            (
                Scalar::null(DType::Primitive(PType::F32, Nullability::Nullable)),
                ScalarValue::Float32(None),
            ),
            (Scalar::from(2.5f64), ScalarValue::Float64(Some(2.5))),
            (
                Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable)),
                ScalarValue::Float64(None),
            ),
            (Scalar::from(true), ScalarValue::Boolean(Some(true))),
            (Scalar::from(false), ScalarValue::Boolean(Some(false))),
            (
                Scalar::null(DType::Bool(Nullability::Nullable)),
                ScalarValue::Boolean(None),
            ),
            (Scalar::null(DType::Null), ScalarValue::Null),
            (
                Scalar::from("hello"),
                ScalarValue::Utf8(Some("hello".to_string())),
            ),
            (
                Scalar::null(DType::Utf8(Nullability::Nullable)),
                ScalarValue::Utf8(None),
            ),
            (
                Scalar::binary(
                    ByteBuffer::from(vec![1u8, 2, 3, 4]),
                    Nullability::NonNullable,
                ),
                ScalarValue::Binary(Some(vec![1u8, 2, 3, 4])),
            ),
            (
                Scalar::null(DType::Binary(Nullability::Nullable)),
                ScalarValue::Binary(None),
            ),
            (
                Scalar::decimal(
                    DecimalValue::I32(1234),
                    DecimalDType::new(5, 2),
                    Nullability::NonNullable,
                ),
                ScalarValue::Decimal32(Some(1234), 5, 2),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(5, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal32(None, 5, 2),
            ),
            (
                Scalar::decimal(
                    DecimalValue::I64(12345),
                    DecimalDType::new(10, 2),
                    Nullability::NonNullable,
                ),
                ScalarValue::Decimal64(Some(12345), 10, 2),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(10, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal64(None, 10, 2),
            ),
            (
                Scalar::decimal(
                    DecimalValue::I128(12345),
                    DecimalDType::new(20, 2),
                    Nullability::NonNullable,
                ),
                ScalarValue::Decimal128(Some(12345), 20, 2),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(20, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal128(None, 20, 2),
            ),
            (
                Scalar::decimal(
                    DecimalValue::I256(i256::from(arrow_i256::from_i128(12345))),
                    DecimalDType::new(50, 10),
                    Nullability::NonNullable,
                ),
                ScalarValue::Decimal256(Some(arrow_i256::from_i128(12345)), 50, 10),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(50, 10),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal256(None, 50, 10),
            ),
        ];

        for (vortex_scalar, expected_df_scalar) in cases {
            assert_eq!(vortex_scalar.try_to_df().unwrap(), expected_df_scalar);
        }
    }

    #[test]
    fn test_from_datafusion_scalars_and_temporals() {
        let scalar_cases = [
            (ScalarValue::Null, Scalar::null(DType::Null)),
            (ScalarValue::Boolean(Some(true)), Scalar::from(true)),
            (
                ScalarValue::Boolean(None),
                Scalar::null(DType::Bool(Nullability::Nullable)),
            ),
            (ScalarValue::Int32(Some(42)), Scalar::from(42i32)),
            (
                ScalarValue::Int32(None),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ),
            (ScalarValue::Float64(Some(2.5)), Scalar::from(2.5f64)),
            (
                ScalarValue::Float64(None),
                Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable)),
            ),
            (
                ScalarValue::Utf8(Some("test".to_string())),
                Scalar::from("test"),
            ),
            (
                ScalarValue::Utf8(None),
                Scalar::null(DType::Utf8(Nullability::Nullable)),
            ),
            (
                ScalarValue::Binary(Some(vec![1, 2, 3])),
                Scalar::binary(ByteBuffer::from(vec![1u8, 2, 3]), Nullability::Nullable),
            ),
            (
                ScalarValue::Binary(None),
                Scalar::null(DType::Binary(Nullability::Nullable)),
            ),
            (
                ScalarValue::Decimal128(Some(12345), 10, 2),
                Scalar::decimal(
                    DecimalValue::I128(12345),
                    DecimalDType::new(10, 2),
                    Nullability::Nullable,
                ),
            ),
            (
                ScalarValue::Decimal128(None, 10, 2),
                Scalar::null(DType::Decimal(
                    DecimalDType::new(10, 2),
                    Nullability::Nullable,
                )),
            ),
            (
                ScalarValue::Decimal256(Some(arrow_i256::from_i128(12345)), 50, 10),
                Scalar::decimal(
                    DecimalValue::I256(i256::from(12345i64)),
                    DecimalDType::new(50, 10),
                    Nullability::Nullable,
                ),
            ),
            (
                ScalarValue::Decimal256(None, 50, 10),
                Scalar::null(DType::Decimal(
                    DecimalDType::new(50, 10),
                    Nullability::Nullable,
                )),
            ),
        ];
        for (df_scalar, expected) in scalar_cases {
            let result = from_df(&df_scalar);
            assert_eq!(result.dtype(), expected.dtype());
            assert_eq!(result, expected);
            assert_eq!(result.is_null(), expected.is_null());
        }

        let temporal_cases = [
            (
                ScalarValue::Date32(Some(18628)),
                Date::new(TimeUnit::Days, Nullability::Nullable).erased(),
                Scalar::from(18628i32),
            ),
            (
                ScalarValue::Date64(Some(1609459200000)),
                Date::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
                Scalar::from(1609459200000i64),
            ),
            (
                ScalarValue::Time32Second(Some(3661)),
                Time::new(TimeUnit::Seconds, Nullability::Nullable).erased(),
                Scalar::from(3661i32),
            ),
            (
                ScalarValue::Time32Millisecond(Some(3661000)),
                Time::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
                Scalar::from(3661000i32),
            ),
            (
                ScalarValue::Time64Microsecond(Some(3661000000)),
                Time::new(TimeUnit::Microseconds, Nullability::Nullable).erased(),
                Scalar::from(3661000000i64),
            ),
            (
                ScalarValue::Time64Nanosecond(Some(3661000000000)),
                Time::new(TimeUnit::Nanoseconds, Nullability::Nullable).erased(),
                Scalar::from(3661000000000i64),
            ),
            (
                ScalarValue::TimestampSecond(Some(1609459200), None),
                Timestamp::new(TimeUnit::Seconds, Nullability::Nullable).erased(),
                Scalar::from(1609459200i64),
            ),
            (
                ScalarValue::TimestampMillisecond(Some(1609459200000), None),
                Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
                Scalar::from(1609459200000i64),
            ),
            (
                ScalarValue::TimestampMicrosecond(Some(1609459200000000), None),
                Timestamp::new(TimeUnit::Microseconds, Nullability::Nullable).erased(),
                Scalar::from(1609459200000000i64),
            ),
            (
                ScalarValue::TimestampNanosecond(Some(1609459200000000000), None),
                Timestamp::new(TimeUnit::Nanoseconds, Nullability::Nullable).erased(),
                Scalar::from(1609459200000000000i64),
            ),
        ];
        for (df_scalar, dtype, value) in temporal_cases {
            let result = from_df(&df_scalar);
            let expected = Scalar::try_new(DType::Extension(dtype), value.into_value()).unwrap();
            assert_eq!(result.dtype(), expected.dtype());
            assert_eq!(result, expected);
        }
    }

    #[test]
    fn test_round_trip_null_and_storage_variants() {
        for original in [
            Scalar::from(42u32),
            Scalar::from(-123i64),
            Scalar::from(2.5f64),
            Scalar::from(true),
            Scalar::from("hello world"),
            Scalar::null(DType::Null),
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Scalar::decimal(
                DecimalValue::I128(12345),
                DecimalDType::new(10, 2),
                Nullability::NonNullable,
            ),
            Scalar::binary(
                ByteBuffer::from(vec![1u8, 2, 3, 4, 5]),
                Nullability::NonNullable,
            ),
        ] {
            let df_scalar = original.try_to_df().unwrap();
            let round_trip = from_df(&df_scalar);
            assert_eq!(round_trip, original);
            assert!(original.dtype().eq_ignore_nullability(round_trip.dtype()));
            assert_eq!(original.is_null(), round_trip.is_null());
        }

        for (vortex_null, expected_df_null) in [
            (Scalar::null(DType::Null), ScalarValue::Null),
            (
                Scalar::null(DType::Bool(Nullability::Nullable)),
                ScalarValue::Boolean(None),
            ),
            (
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                ScalarValue::Int32(None),
            ),
            (
                Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable)),
                ScalarValue::Float64(None),
            ),
            (
                Scalar::null(DType::Utf8(Nullability::Nullable)),
                ScalarValue::Utf8(None),
            ),
            (
                Scalar::null(DType::Binary(Nullability::Nullable)),
                ScalarValue::Binary(None),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(20, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal128(None, 20, 2),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(10, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal64(None, 10, 2),
            ),
            (
                Scalar::null(DType::Decimal(
                    DecimalDType::new(5, 2),
                    Nullability::Nullable,
                )),
                ScalarValue::Decimal32(None, 5, 2),
            ),
        ] {
            assert_eq!(vortex_null.try_to_df().unwrap(), expected_df_null);
            let back = from_df(&expected_df_null);
            assert!(back.is_null());
            assert_eq!(back.dtype(), vortex_null.dtype());
        }

        for variant in [
            ScalarValue::Utf8(Some("test string".to_string())),
            ScalarValue::Utf8View(Some("test string".to_string())),
            ScalarValue::LargeUtf8(Some("test string".to_string())),
        ] {
            let result = from_df(&variant);
            assert_eq!(result.dtype(), &DType::Utf8(Nullability::NonNullable));
            assert_eq!(result.as_utf8().value().unwrap().as_str(), "test string");
        }

        for variant in [
            ScalarValue::Binary(Some(vec![1u8, 2, 3, 4, 5])),
            ScalarValue::BinaryView(Some(vec![1u8, 2, 3, 4, 5])),
            ScalarValue::LargeBinary(Some(vec![1u8, 2, 3, 4, 5])),
            ScalarValue::FixedSizeBinary(5, Some(vec![1u8, 2, 3, 4, 5])),
        ] {
            let result = from_df(&variant);
            assert_eq!(result.dtype(), &DType::Binary(Nullability::Nullable));
            let result_bytes: Vec<u8> = result
                .as_binary()
                .value()
                .cloned()
                .unwrap()
                .into_bytes()
                .into();
            assert_eq!(result_bytes, vec![1u8, 2, 3, 4, 5]);
        }
    }

    /// A DataFusion struct whose child field carries Arrow extension metadata: the struct dtype
    /// derived from the Arrow type keeps the extension, so the child scalars must keep it too or
    /// `Scalar::struct_` rejects them.
    #[test]
    fn struct_from_df_preserves_extension_child() -> VortexResult<()> {
        use arrow_array::FixedSizeBinaryArray;
        use arrow_schema::extension::Uuid as ArrowUuid;
        use vortex::encodings::uuid::Uuid;

        let mut id_field = Field::new("id", DataType::FixedSizeBinary(16), false);
        id_field.try_with_extension_type(ArrowUuid)?;
        let ids = FixedSizeBinaryArray::try_from_iter([*b"0123456789abcdef"].into_iter())?;
        let struct_array = StructArray::try_new(
            Fields::from(vec![Arc::new(id_field)]),
            vec![Arc::new(ids) as ArrowArrayRef],
            None,
        )?;

        let scalar = from_df(&ScalarValue::Struct(Arc::new(struct_array)));
        let DType::Struct(fields, _) = scalar.dtype() else {
            panic!("expected a struct dtype, got {}", scalar.dtype());
        };
        let id_dtype = fields.field_by_index(0).vortex_expect("one field");
        assert!(
            id_dtype.as_extension().is::<Uuid>(),
            "expected a Uuid extension field, got {id_dtype}"
        );
        assert!(scalar.dtype().is_nullable());
        assert_eq!(fields.names(), ["id"]);
        assert!(!id_dtype.is_nullable());
        let id = scalar.as_struct().field("id").vortex_expect("id field");
        assert_eq!(
            id.as_extension().to_storage_scalar(),
            Scalar::fixed_size_list(
                DType::Primitive(PType::U8, Nullability::NonNullable),
                b"0123456789abcdef"
                    .iter()
                    .copied()
                    .map(Scalar::from)
                    .collect(),
                Nullability::NonNullable,
            )
        );
        Ok(())
    }

    #[test]
    fn struct_scalar_round_trips() -> VortexResult<()> {
        let dtype = DType::Struct(
            StructFields::new(
                FieldNames::from(["x", "y"]),
                vec![
                    DType::Primitive(PType::F64, Nullability::NonNullable),
                    DType::Primitive(PType::F64, Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        );
        let original = Scalar::struct_(
            dtype,
            vec![Scalar::from(-111.7610f64), Scalar::from(34.8697f64)],
        );

        let df = original.try_to_df()?;
        assert!(matches!(df, ScalarValue::Struct(_)));

        // Check the recovered struct directly against the original values.
        let back = from_df(&df);
        assert_eq!(back.dtype(), &original.dtype().as_nullable());
        assert_eq!(back, original);
        Ok(())
    }

    #[test]
    fn null_struct_scalar_round_trips() -> VortexResult<()> {
        let dtype = DType::Struct(
            StructFields::new(
                FieldNames::from(["x", "y"]),
                vec![
                    DType::Primitive(PType::F64, Nullability::Nullable),
                    DType::Primitive(PType::F64, Nullability::Nullable),
                ],
            ),
            Nullability::Nullable,
        );

        let df = Scalar::null(dtype.clone()).try_to_df()?;
        assert!(matches!(df, ScalarValue::Struct(_)));
        let back = from_df(&df);
        assert!(back.is_null());
        assert_eq!(back.dtype(), &dtype);
        Ok(())
    }

    #[rstest]
    #[case::list(Scalar::null(DType::List(
        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
        Nullability::Nullable
    )))]
    #[case::fixed_size_list(Scalar::null(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
        2,
        Nullability::Nullable
    )))]
    #[case::union(Scalar::null(DType::Union(
        UnionVariants::new(
            ["a"].into(),
            vec![DType::Primitive(PType::I32, Nullability::Nullable)],
        )
        .unwrap(),
        Nullability::Nullable,
    )))]
    fn unsupported_vortex_scalars_return_errors(#[case] scalar: Scalar) {
        let err = scalar.try_to_df().unwrap_err();

        assert!(err.to_string().contains("unsupported scalar type"), "{err}");
    }

    #[rstest]
    #[case::value(false, false)]
    #[case::null(true, false)]
    #[case::nested(false, true)]
    fn test_bare_extension_scalar_cannot_lose_its_dtype(
        #[case] null: bool,
        #[case] nested: bool,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(
            ExtDType::<Json>::try_new(EmptyMetadata, Nullability::Nullable)?.erased(),
        );
        let scalar = Scalar::try_new(
            dtype.clone(),
            (!null).then(|| vortex::scalar::ScalarValue::from(r#"{"x":1}"#)),
        )?;
        let scalar = if nested {
            Scalar::struct_(
                DType::Struct(
                    StructFields::new(FieldNames::from(["json"]), vec![dtype]),
                    Nullability::NonNullable,
                ),
                vec![scalar],
            )
        } else {
            scalar
        };

        let error = scalar
            .try_to_df()
            .expect_err("extension metadata cannot fit in a ScalarValue");
        assert!(
            error
                .to_string()
                .contains("requires a dedicated extension representation")
        );

        Ok(())
    }

    /// Wraps `value` in a `ScalarValue::RunEndEncoded`, as DataFusion represents a scalar taken
    /// from a run-end-encoded array.
    fn run_end_encoded(value: ScalarValue) -> ScalarValue {
        let run_ends_field = Arc::new(Field::new("run_ends", DataType::Int32, false));
        let values_field = Arc::new(Field::new("values", value.data_type(), true));
        ScalarValue::RunEndEncoded(run_ends_field, values_field, Box::new(value))
    }

    #[test]
    fn test_run_end_encoded_from_datafusion() {
        let cases = [
            (ScalarValue::Null, Scalar::null(DType::Null)),
            (ScalarValue::Boolean(Some(true)), Scalar::from(true)),
            (
                ScalarValue::Boolean(None),
                Scalar::null(DType::Bool(Nullability::Nullable)),
            ),
            (ScalarValue::Int32(Some(42)), Scalar::from(42i32)),
            (
                ScalarValue::Int32(None),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ),
            (
                ScalarValue::Utf8(Some("test".to_string())),
                Scalar::from("test"),
            ),
            (
                ScalarValue::Utf8(None),
                Scalar::null(DType::Utf8(Nullability::Nullable)),
            ),
            (
                ScalarValue::Binary(Some(vec![1, 2, 3])),
                Scalar::binary(ByteBuffer::from(vec![1u8, 2, 3]), Nullability::Nullable),
            ),
            (
                ScalarValue::Decimal128(Some(12345), 10, 2),
                Scalar::decimal(
                    DecimalValue::I128(12345),
                    DecimalDType::new(10, 2),
                    Nullability::Nullable,
                ),
            ),
        ];
        for (inner, expected_vortex) in cases {
            let result = from_df(&run_end_encoded(inner));
            assert_eq!(result.dtype(), expected_vortex.dtype());
            assert_eq!(result, expected_vortex);
            assert_eq!(result.is_null(), expected_vortex.is_null());
        }
    }

    /// A run-end-encoded scalar whose values are themselves dictionary-encoded, mirroring the
    /// physical layout DataFusion uses for run-end-encoded string columns.
    #[test]
    fn run_end_encoded_over_dictionary_unwraps_to_the_inner_value() {
        let dictionary = ScalarValue::Dictionary(
            Box::new(DataType::UInt32),
            Box::new(ScalarValue::Utf8(Some("hello".to_string()))),
        );

        let result = from_df(&run_end_encoded(dictionary));

        assert_eq!(result.dtype(), &DType::Utf8(Nullability::NonNullable));
        assert_eq!(result.as_utf8().value().unwrap().as_str(), "hello");
    }
}
