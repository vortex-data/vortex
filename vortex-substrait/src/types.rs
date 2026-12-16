// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use substrait::proto::Type;
use substrait::proto::r#type::Kind;
use substrait::proto::r#type::List;
use substrait::proto::r#type::Nullability as ProtoNullability;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_temporal::datetime::Date;
use vortex_temporal::datetime::Time;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_uuid::Uuid;
use vortex_uuid::UuidMetadata;

use crate::Decoder;
use crate::unsupported;

impl Decoder<'_> {
    // PyArrow still emits the original microsecond timestamp and time wire types.
    #[allow(deprecated)]
    pub(super) fn dtype(&self, ty: &Type, force_nullable: bool) -> VortexResult<DType> {
        let nullability = |value| {
            if force_nullable {
                Ok(Nullability::Nullable)
            } else {
                nullability(value)
            }
        };
        let integer = |ptype: PType, variation, nullable| -> VortexResult<DType> {
            let unsigned = self.variations.get(&variation).is_some_and(|name| {
                let name = name.trim().to_ascii_lowercase().replace(['_', '-'], "");
                let bits = ptype.bit_width();
                name.starts_with("unsigned")
                    || name == format!("u{bits}")
                    || name == format!("uint{bits}")
            });
            let ptype = if unsigned { ptype.to_unsigned() } else { ptype };
            Ok(DType::Primitive(ptype, nullability(nullable)?))
        };
        let kind = ty
            .kind
            .as_ref()
            .ok_or_else(|| vortex_err!("Missing Substrait type"))?;
        Ok(match kind {
            Kind::Bool(t) => DType::Bool(nullability(t.nullability)?),
            Kind::I8(t) => integer(PType::I8, t.type_variation_reference, t.nullability)?,
            Kind::I16(t) => integer(PType::I16, t.type_variation_reference, t.nullability)?,
            Kind::I32(t) => integer(PType::I32, t.type_variation_reference, t.nullability)?,
            Kind::I64(t) => integer(PType::I64, t.type_variation_reference, t.nullability)?,
            Kind::Fp32(t) => DType::Primitive(PType::F32, nullability(t.nullability)?),
            Kind::Fp64(t) => DType::Primitive(PType::F64, nullability(t.nullability)?),
            Kind::String(t) => DType::Utf8(nullability(t.nullability)?),
            Kind::FixedChar(t) => DType::Utf8(nullability(t.nullability)?),
            Kind::Varchar(t) => DType::Utf8(nullability(t.nullability)?),
            Kind::Binary(t) => DType::Binary(nullability(t.nullability)?),
            Kind::FixedBinary(t) => {
                DType::FixedSizeBinary(t.length.try_into()?, nullability(t.nullability)?)
            }
            Kind::Uuid(t) => uuid(nullability(t.nullability)?)?,
            Kind::Decimal(t) => {
                DType::Decimal(decimal(t.precision, t.scale)?, nullability(t.nullability)?)
            }
            Kind::Date(t) => date(nullability(t.nullability)?),
            Kind::Time(t) => time(TimeUnit::Microseconds, nullability(t.nullability)?),
            Kind::PrecisionTime(t) => time(unit(t.precision)?, nullability(t.nullability)?),
            Kind::Timestamp(t) => {
                timestamp(TimeUnit::Microseconds, false, nullability(t.nullability)?)
            }
            Kind::TimestampTz(t) => {
                timestamp(TimeUnit::Microseconds, true, nullability(t.nullability)?)
            }
            Kind::PrecisionTimestamp(t) => {
                timestamp(unit(t.precision)?, false, nullability(t.nullability)?)
            }
            Kind::PrecisionTimestampTz(t) => {
                timestamp(unit(t.precision)?, true, nullability(t.nullability)?)
            }
            Kind::List(t) => self.list_type(t, nullability(t.nullability)?)?,
            Kind::UserDefined(t) => {
                // Arrow represents unsigned integer nulls with extension-backed types.
                let ptype = [
                    self.types.get(&t.type_reference),
                    self.variations.get(&t.type_variation_reference),
                ]
                .into_iter()
                .flatten()
                .find_map(|name| match *name {
                    "u8" => Some(PType::U8),
                    "u16" => Some(PType::U16),
                    "u32" => Some(PType::U32),
                    "u64" => Some(PType::U64),
                    _ => None,
                })
                .ok_or_else(|| unsupported("user-defined type"))?;
                DType::Primitive(ptype, nullability(t.nullability)?)
            }
            _ => return Err(unsupported("type")),
        })
    }

    pub(super) fn list_type(&self, list: &List, nullable: Nullability) -> VortexResult<DType> {
        let child = list
            .r#type
            .as_ref()
            .ok_or_else(|| vortex_err!("Missing list element type"))?;
        Ok(DType::List(self.dtype(child, false)?.into(), nullable))
    }
}

pub(super) fn nullability(raw: i32) -> VortexResult<Nullability> {
    match ProtoNullability::try_from(raw)? {
        ProtoNullability::Nullable => Ok(Nullability::Nullable),
        ProtoNullability::Required => Ok(Nullability::NonNullable),
        ProtoNullability::Unspecified => vortex_bail!("Missing Substrait nullability"),
    }
}

pub(super) fn unit(precision: i32) -> VortexResult<TimeUnit> {
    match precision {
        0 => Ok(TimeUnit::Seconds),
        3 => Ok(TimeUnit::Milliseconds),
        6 => Ok(TimeUnit::Microseconds),
        9 => Ok(TimeUnit::Nanoseconds),
        _ => vortex_bail!("Unsupported Substrait temporal precision {precision}"),
    }
}

pub(super) fn decimal(precision: i32, scale: i32) -> VortexResult<DecimalDType> {
    DecimalDType::try_new(precision.try_into()?, scale.try_into()?)
}

pub(super) fn uuid(nullable: Nullability) -> VortexResult<DType> {
    Ok(DType::Extension(
        ExtDType::<Uuid>::try_new(UuidMetadata::default(), nullable)?.erased(),
    ))
}

pub(super) fn date(nullable: Nullability) -> DType {
    DType::Extension(Date::new(TimeUnit::Days, nullable).erased())
}

pub(super) fn time(unit: TimeUnit, nullable: Nullability) -> DType {
    DType::Extension(Time::new(unit, nullable).erased())
}

pub(super) fn timestamp(unit: TimeUnit, utc: bool, nullable: Nullability) -> DType {
    let tz = utc.then(|| "UTC".into());
    DType::Extension(Timestamp::new_with_tz(unit, tz, nullable).erased())
}
