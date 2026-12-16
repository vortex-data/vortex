// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use substrait::proto::expression::Literal;
use substrait::proto::expression::literal::LiteralType;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::check_time_of_day;

use crate::Decoder;
use crate::types;
use crate::types::unit;
use crate::unsupported;

impl Decoder<'_> {
    pub(super) fn literal(&self, literal: &Literal) -> VortexResult<Scalar> {
        self.literal_with_unit(literal, None)
    }

    // Legacy time and timestamp fields are still written by PyArrow.
    #[allow(deprecated)]
    pub(super) fn literal_with_unit(
        &self,
        literal: &Literal,
        utc_unit: Option<TimeUnit>,
    ) -> VortexResult<Scalar> {
        let n = Nullability::from(literal.nullable);
        let value = literal
            .literal_type
            .as_ref()
            .ok_or_else(|| vortex_err!("Missing Substrait literal type"))?;
        Ok(match value {
            LiteralType::Boolean(v) => Scalar::bool(*v, n),
            LiteralType::I8(v) => Scalar::primitive(i8::try_from(*v)?, n),
            LiteralType::I16(v) => Scalar::primitive(i16::try_from(*v)?, n),
            LiteralType::I32(v) => Scalar::primitive(*v, n),
            LiteralType::I64(v) => Scalar::primitive(*v, n),
            LiteralType::Fp32(v) => Scalar::primitive(*v, n),
            LiteralType::Fp64(v) => Scalar::primitive(*v, n),
            LiteralType::Decimal(v) => {
                let bytes = v
                    .value
                    .as_slice()
                    .try_into()
                    .map_err(|_| vortex_err!("Substrait decimal must contain 16 bytes"))?;
                let value = DecimalValue::I128(i128::from_le_bytes(bytes));
                Scalar::try_decimal(value, types::decimal(v.precision, v.scale)?, n)?
            }
            LiteralType::String(v) => Scalar::utf8(v.as_str(), n),
            LiteralType::FixedChar(v) => {
                vortex_ensure!(
                    !v.is_empty(),
                    "Substrait fixed_char must contain at least one character"
                );
                Scalar::utf8(v.as_str(), n)
            }
            LiteralType::VarChar(v) => {
                vortex_ensure!(
                    v.length > 0 && v.value.chars().count() <= usize::try_from(v.length)?,
                    "Invalid Substrait var_char length"
                );
                Scalar::utf8(v.value.as_str(), n)
            }
            LiteralType::Uuid(bytes) => {
                vortex_ensure!(
                    bytes.len() == 16,
                    "Substrait UUID literals must contain 16 bytes"
                );
                // Both Substrait and Vortex use network byte order.
                let values = bytes
                    .iter()
                    .map(|&b| Some(ScalarValue::Primitive(b.into())))
                    .collect();
                Scalar::try_new(types::uuid(n)?, Some(ScalarValue::Tuple(values)))?
            }
            LiteralType::Binary(v) => Scalar::binary(v.clone(), n),
            LiteralType::FixedBinary(v) => Scalar::fixed_size_binary(v.clone(), n),
            LiteralType::Date(v) => {
                Scalar::try_new(types::date(n), Some(ScalarValue::Primitive((*v).into())))?
            }
            LiteralType::Time(v) => time(*v, TimeUnit::Microseconds, n)?,
            LiteralType::PrecisionTime(v) => time(v.value, unit(v.precision)?, n)?,
            LiteralType::Timestamp(v) => timestamp(*v, TimeUnit::Microseconds, false, n)?,
            LiteralType::TimestampTz(v) => {
                // PyArrow normalizes second and millisecond fields to microseconds.
                let (unit, divisor) = match utc_unit {
                    Some(TimeUnit::Seconds) => (TimeUnit::Seconds, 1_000_000),
                    Some(TimeUnit::Milliseconds) => (TimeUnit::Milliseconds, 1_000),
                    _ => (TimeUnit::Microseconds, 1),
                };
                vortex_ensure!(
                    v % divisor == 0,
                    "UTC timestamp literal cannot be represented exactly in {unit}"
                );
                timestamp(v / divisor, unit, true, n)?
            }
            LiteralType::PrecisionTimestamp(v) => timestamp(v.value, unit(v.precision)?, false, n)?,
            LiteralType::PrecisionTimestampTz(v) => {
                timestamp(v.value, unit(v.precision)?, true, n)?
            }
            LiteralType::Null(t) => Scalar::null(self.dtype(t, true)?),
            LiteralType::List(list) => self.list(&list.values, n)?,
            LiteralType::EmptyList(t) => {
                let dtype = self.list_type(t, types::nullability(t.nullability)?)?;
                Scalar::try_new(dtype, Some(ScalarValue::Tuple(Vec::new())))?
            }
            _ => return Err(unsupported("literal")),
        })
    }

    fn list(&self, items: &[Literal], nullable: Nullability) -> VortexResult<Scalar> {
        let (first, rest) = items.split_first().ok_or_else(|| {
            vortex_err!("Use empty_list to specify the element type of an empty Substrait list")
        })?;
        let (mut element, first) = self.literal(first)?.into_parts();
        let mut values = Vec::with_capacity(items.len());
        values.push(first);
        for item in rest {
            let (dtype, value) = self.literal(item)?.into_parts();
            if element != dtype {
                element = merge_element_types(&element, &dtype)?;
            }
            values.push(value);
        }
        let dtype = DType::List(element.into(), nullable);
        Scalar::try_new(dtype, Some(ScalarValue::Tuple(values)))
    }
}

// Empty lists declare their element type while populated lists infer it. A typed
// null in either branch widens nullability only at the corresponding depth.
fn merge_element_types(left: &DType, right: &DType) -> VortexResult<DType> {
    if let (DType::List(a, na), DType::List(b, nb)) = (left, right) {
        return Ok(DType::List(merge_element_types(a, b)?.into(), *na | *nb));
    }
    vortex_ensure!(
        left.eq_ignore_nullability(right),
        "Substrait list elements must share a type"
    );
    Ok(left.union_nullability(right.nullability()))
}

fn time(value: i64, unit: TimeUnit, nullable: Nullability) -> VortexResult<Scalar> {
    check_time_of_day(value, unit)?;
    let storage = match unit {
        TimeUnit::Seconds | TimeUnit::Milliseconds => i32::try_from(value)?.into(),
        _ => value.into(),
    };
    Scalar::try_new(
        types::time(unit, nullable),
        Some(ScalarValue::Primitive(storage)),
    )
}

fn timestamp(value: i64, unit: TimeUnit, utc: bool, nullable: Nullability) -> VortexResult<Scalar> {
    let dtype = types::timestamp(unit, utc, nullable);
    Scalar::try_new(dtype, Some(ScalarValue::Primitive(value.into())))
}
