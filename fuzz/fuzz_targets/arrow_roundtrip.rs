// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzz Arrow round trips for flat dtypes, extensions, and Parquet Variant.
//!
//! Flat arrays and most extension storage use [`ArbitraryArray`]. Types that constrain their
//! storage, such as JSON and WKB, need valid payloads. [`check_containers`] checks the same rows
//! at the top level and inside Arrow containers.

#![no_main]

use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::LazyLock;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use arrow_array::Array;
use arrow_array::DictionaryArray;
use arrow_array::StringArray;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use libfuzzer_sys::fuzz_target;
use vortex::encodings::enums;
use vortex::encodings::enums::Enum;
use vortex::encodings::enums::EnumMetadata;
use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::test_harness::check_containers;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_fuzz::variant::encode;
use vortex_fuzz::variant::unshredded;
use vortex_json::Json;
use vortex_parquet_variant::unify_variant_shredding;
use vortex_session::VortexSession;
use vortex_spatial::extension::Dimension;
use vortex_spatial::extension::LineString;
use vortex_spatial::extension::MultiLineString;
use vortex_spatial::extension::MultiPoint;
use vortex_spatial::extension::MultiPolygon;
use vortex_spatial::extension::Point;
use vortex_spatial::extension::Polygon;
use vortex_spatial::extension::Rect;
use vortex_spatial::extension::SpatialMetadata;
use vortex_spatial::extension::WellKnownBinary;
use vortex_temporal::datetime::Date;
use vortex_temporal::datetime::Time;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_tensor::fixed_shape_tensor::FixedShapeTensor;
use vortex_tensor::fixed_shape_tensor::FixedShapeTensorMetadata;
use vortex_tensor::vector::Vector;
use vortex_tensor::vector::VectorMetadata;
use vortex_uuid::Uuid;
use vortex_uuid::UuidMetadata;

const MAX_LEN: usize = 32;

static ARROW_ROUND_TRIP_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    enums::initialize(&session);
    vortex_uuid::initialize(&session);
    vortex_json::initialize(&session);
    vortex_parquet_variant::initialize(&session);
    vortex_tensor::initialize(&session);
    vortex_spatial::initialize(&session);
    session
});

/// The logical type family selected by the first byte of a fuzz input.
#[derive(Clone, Copy, Debug)]
enum LogicalKind {
    Uuid,
    Json,
    Vector,
    FixedShapeTensor,
    Date,
    Time,
    Timestamp,
    Point,
    Rect,
    LineString,
    MultiPoint,
    Polygon,
    MultiLineString,
    MultiPolygon,
    WellKnownBinary,
    Variant,
    Enum,
    Flat,
}

impl<'a> Arbitrary<'a> for LogicalKind {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        u.choose(&[
            Self::Uuid,
            Self::Json,
            Self::Vector,
            Self::FixedShapeTensor,
            Self::Date,
            Self::Time,
            Self::Timestamp,
            Self::Point,
            Self::Rect,
            Self::LineString,
            Self::MultiPoint,
            Self::Polygon,
            Self::MultiLineString,
            Self::MultiPolygon,
            Self::WellKnownBinary,
            Self::Variant,
            Self::Enum,
            Self::Flat,
        ])
        .copied()
    }
}

#[derive(Debug)]
struct EnumInput {
    /// Unique variant names in code order.
    variants: Vec<String>,
    /// Row codes indexing `variants`, or `None` for a null row.
    codes: Vec<Option<u32>>,
    /// Empty dictionaries require nullable storage.
    nullability: Nullability,
}

impl EnumInput {
    fn arbitrary(
        u: &mut Unstructured<'_>,
        len: usize,
        nullability: Nullability,
    ) -> arbitrary::Result<Self> {
        let variant_count = u.int_in_range(0u32..=16)?;
        let nullable = nullability.is_nullable() || variant_count == 0;
        let variants = (0..variant_count)
            .map(|index| Ok(format!("{}-{index}", u.arbitrary::<u8>()?)))
            .collect::<arbitrary::Result<_>>()?;

        let codes = (0..len)
            .map(|_| {
                if variant_count == 0 || (nullable && u.arbitrary::<bool>()?) {
                    return Ok(None);
                }

                u.int_in_range(0..=variant_count - 1).map(Some)
            })
            .collect::<arbitrary::Result<_>>()?;

        Ok(Self {
            variants,
            codes,
            nullability: nullable.into(),
        })
    }

    fn array(&self) -> VortexResult<ArrayRef> {
        let metadata = EnumMetadata::try_new(&self.variants)?;
        let dtype = ExtDType::<Enum>::try_new(metadata, self.nullability)?.erased();

        let codes = match self.nullability {
            Nullability::Nullable => PrimitiveArray::from_option_iter(self.codes.iter().copied()),
            Nullability::NonNullable => PrimitiveArray::from_iter(self.codes.iter().map(|code| {
                code.vortex_expect("EnumInput::arbitrary assigns each non-nullable row a code")
            })),
        };

        Ok(ExtensionArray::try_new(dtype, codes.into_array())?.into_array())
    }
}

/// An array with valid storage for its logical dtype.
///
/// Input decoding errors are returned to the fuzz engine. Failures to construct the selected
/// dtype or wrap its generated storage are generator defects and panic.
#[derive(Debug)]
struct VariantInput {
    rows: Vec<Scalar>,
    chunks: Vec<ArrayRef>,
    nullability: Nullability,
}

impl VariantInput {
    fn arbitrary(
        u: &mut Unstructured<'_>,
        len: usize,
        nullability: Nullability,
    ) -> arbitrary::Result<Self> {
        let dtype = DType::Variant(nullability);
        let rows = (0..len).map(|_| random_scalar(u, &dtype, &[]));
        let rows = rows.collect::<arbitrary::Result<Vec<_>>>()?;
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < len {
            let end = start + u.int_in_range(1..=len - start)?;
            chunks.push(encode(u, &rows[start..end], nullability)?);
            start = end;
        }
        Ok(Self {
            rows,
            chunks,
            nullability,
        })
    }
}

#[derive(Debug)]
enum ArrowRoundTrip {
    /// Storage was generated from this array's dtype.
    Array(ArrayRef),
    /// An enum with an independent record of its codes and declared variants.
    Enum(EnumInput),
    Variant(VariantInput),
}

impl<'a> Arbitrary<'a> for ArrowRoundTrip {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let kind = u.arbitrary::<LogicalKind>()?;

        if matches!(kind, LogicalKind::Flat) {
            let dtype = DType::arbitrary_flat(u)?;

            return arbitrary_array(u, dtype, 0..=MAX_LEN).map(Self::Array);
        }

        let nullability = Nullability::from(u.arbitrary::<bool>()?);
        let len = u.int_in_range(0..=MAX_LEN)?;

        if matches!(kind, LogicalKind::Variant) {
            return VariantInput::arbitrary(u, len, nullability).map(Self::Variant);
        }

        if matches!(kind, LogicalKind::Enum) {
            return Ok(Self::Enum(EnumInput::arbitrary(u, len, nullability)?));
        }

        let dtype = kind.arbitrary_dtype(u, nullability)?;
        let storage = kind.arbitrary_storage(u, &dtype, len)?;

        Ok(Self::Array(
            ExtensionArray::try_new(dtype, storage)
                .vortex_expect("storage was generated from the extension's storage dtype")
                .into_array(),
        ))
    }
}

impl ArrowRoundTrip {
    /// Checks dtype and value preservation through Arrow, including inferred export.
    #[track_caller]
    fn check(self) {
        match self {
            Self::Array(array) => {
                check_containers(array, &mut ARROW_ROUND_TRIP_SESSION.create_execution_ctx())
            }
            Self::Enum(input) => check_enum(&input),
            Self::Variant(input) => check_variant(input),
        }
        .vortex_expect("Arrow transport must preserve dtype and stored values");
    }
}

fn check_enum(input: &EnumInput) -> VortexResult<()> {
    let mut ctx = ARROW_ROUND_TRIP_SESSION.create_execution_ctx();
    let arrow = ARROW_ROUND_TRIP_SESSION.arrow();
    let array = input.array()?;
    let expected: Arc<dyn Array> = Arc::new(DictionaryArray::try_new(
        UInt32Array::from(input.codes.clone()),
        Arc::new(StringArray::from_iter_values(&input.variants)),
    )?);
    let field = Field::new_dictionary(
        "value",
        DataType::UInt32,
        DataType::Utf8,
        input.nullability.into(),
    )
    .with_dict_is_ordered(true);

    let inferred = arrow.to_arrow_field(field.name(), array.dtype())?;
    // Arrow field equality does not check the ordered flag.
    assert_eq!(inferred.dict_is_ordered(), Some(true));
    assert_eq!(inferred, field);
    assert!(arrow.from_arrow_field(&field).is_err());
    assert_arrays_eq!(
        arrow.from_arrow_array(Arc::clone(&expected), &field)?,
        array,
        &mut ctx
    );

    let expected = expected.as_dictionary::<UInt32Type>();
    for target in [Some(&field), None] {
        let exported = array.clone().execute_arrow(target, &mut ctx)?;
        exported.to_data().validate_full()?;
        let exported = exported.as_dictionary::<UInt32Type>();
        assert_eq!(exported.keys(), expected.keys());
        assert_eq!(exported.values().to_data(), expected.values().to_data());
    }

    Ok(())
}

fn check_variant(input: VariantInput) -> VortexResult<()> {
    let mut ctx = ARROW_ROUND_TRIP_SESSION.create_execution_ctx();
    let arrow = ARROW_ROUND_TRIP_SESSION.arrow();
    let dtype = DType::Variant(input.nullability);
    let plain = unshredded(&input.rows, input.nullability);
    check_containers(plain, &mut ctx)?;

    let field = arrow.to_arrow_field("value", &dtype)?;
    let chunked = ChunkedArray::try_new(input.chunks, dtype)?.into_array();
    let unified = unify_variant_shredding(chunked, &mut ctx)?;
    let exported = unified.execute_arrow(Some(&field), &mut ctx)?;
    let restored = arrow.from_arrow_array(exported, &field)?;
    assert_eq!(restored.len(), input.rows.len());
    for (row, expected) in input.rows.iter().enumerate() {
        let actual = restored.execute_scalar(row, &mut ctx)?;
        assert!(
            variant_scalars_equal(&actual, expected),
            "row {row}: {actual} vs {expected}"
        );
    }

    Ok(())
}

/// Generates `len` Time values in `[0, 1 day)`, the range that `vortex.time` scalars accept.
fn arbitrary_time_storage(
    u: &mut Unstructured<'_>,
    unit: TimeUnit,
    dtype: &DType,
    len: usize,
) -> arbitrary::Result<ArrayRef> {
    let units_per_day = unit.units_per_day();

    let mut values = Vec::with_capacity(len);
    let mut valid = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(u.int_in_range(0..=units_per_day - 1)?);
        valid.push(!dtype.is_nullable() || u.arbitrary::<bool>()?);
    }
    let validity = match dtype.nullability() {
        Nullability::NonNullable => Validity::NonNullable,
        Nullability::Nullable => Validity::from_iter(valid),
    };

    let storage = match dtype.as_ptype() {
        PType::I32 => PrimitiveArray::new(
            values
                .into_iter()
                .map(|v| {
                    i32::try_from(v).vortex_expect("seconds and milliseconds in a day fit i32")
                })
                .collect::<Buffer<i32>>(),
            validity,
        ),
        PType::I64 => PrimitiveArray::new(values.into_iter().collect::<Buffer<i64>>(), validity),
        ptype => unreachable!("Time storage is i32 or i64, got {ptype}"),
    };
    Ok(storage.into_array())
}

impl LogicalKind {
    /// Generates a dtype whose storage satisfies the selected extension's construction rules.
    fn arbitrary_dtype(
        self,
        u: &mut Unstructured<'_>,
        nullability: Nullability,
    ) -> arbitrary::Result<ExtDTypeRef> {
        let spatial = SpatialMetadata::new(u.arbitrary::<bool>()?.then(|| "EPSG:4326".into()));
        let width = u.int_in_range(0u32..=4)?;
        let ptype = *u.choose(&[PType::F16, PType::F32, PType::F64])?;
        let unit = *u.choose(&[
            TimeUnit::Seconds,
            TimeUnit::Milliseconds,
            TimeUnit::Microseconds,
            TimeUnit::Nanoseconds,
        ])?;

        let dtype = match self {
            Self::Uuid => ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), nullability)
                .vortex_expect("UUID storage is a fixed-size list of 16 non-nullable bytes")
                .erased(),
            Self::Json => ExtDType::try_with_vtable(Json, EmptyMetadata, nullability)
                .vortex_expect("JSON storage was constructed as UTF-8")
                .erased(),
            Self::Vector => ExtDType::try_with_vtable(
                Vector,
                VectorMetadata::try_new(ptype, width)
                    .vortex_expect("vector element type was selected from floats"),
                nullability,
            )
            .vortex_expect("vector storage is a fixed-size list of non-nullable floats")
            .erased(),
            Self::FixedShapeTensor => ExtDType::try_with_vtable(
                FixedShapeTensor,
                FixedShapeTensorMetadata::new(ptype, vec![width as usize]),
                nullability,
            )
            .vortex_expect("tensor shape and fixed-size-list storage have the same width")
            .erased(),
            Self::Date => Date::try_new(
                if u.arbitrary()? {
                    TimeUnit::Days
                } else {
                    TimeUnit::Milliseconds
                },
                nullability,
            )
            .vortex_expect("date unit was selected from days and milliseconds")
            .erased(),
            Self::Time => Time::try_new(unit, nullability)
                .vortex_expect("time unit was selected from seconds through nanoseconds")
                .erased(),
            Self::Timestamp => Timestamp::try_new_with_tz(
                unit,
                u.arbitrary::<bool>()?.then(|| "UTC".into()),
                nullability,
            )
            .vortex_expect("timestamp unit was selected from seconds through nanoseconds")
            .erased(),
            Self::Point => {
                ExtDType::try_with_vtable(Point, spatial.with_dimension(Dimension::Xy), nullability)
                    .vortex_expect("point metadata declares XY coordinates")
                    .erased()
            }
            Self::Rect => {
                ExtDType::try_with_vtable(Rect, spatial.with_dimension(Dimension::Xy), nullability)
                    .vortex_expect("rect metadata declares XY coordinates")
                    .erased()
            }
            Self::LineString => ExtDType::try_with_vtable(
                LineString,
                spatial.with_dimension(Dimension::Xy),
                nullability,
            )
            .vortex_expect("linestring metadata declares XY coordinates")
            .erased(),
            Self::MultiPoint => ExtDType::try_with_vtable(
                MultiPoint,
                spatial.with_dimension(Dimension::Xy),
                nullability,
            )
            .vortex_expect("multipoint metadata declares XY coordinates")
            .erased(),
            Self::Polygon => ExtDType::try_with_vtable(
                Polygon,
                spatial.with_dimension(Dimension::Xy),
                nullability,
            )
            .vortex_expect("polygon metadata declares XY coordinates")
            .erased(),
            Self::MultiLineString => ExtDType::try_with_vtable(
                MultiLineString,
                spatial.with_dimension(Dimension::Xy),
                nullability,
            )
            .vortex_expect("multilinestring metadata declares XY coordinates")
            .erased(),
            Self::MultiPolygon => ExtDType::try_with_vtable(
                MultiPolygon,
                spatial.with_dimension(Dimension::Xy),
                nullability,
            )
            .vortex_expect("multipolygon metadata declares XY coordinates")
            .erased(),
            Self::WellKnownBinary => {
                ExtDType::try_with_vtable(WellKnownBinary, spatial, nullability)
                    .vortex_expect("WKB metadata has no coordinate dimension")
                    .erased()
            }
            Self::Flat | Self::Variant | Self::Enum => {
                unreachable!("ArrowRoundTrip::arbitrary generates these arrays directly")
            }
        };

        Ok(dtype)
    }

    /// Generates storage with valid JSON and WKB payloads for types that constrain their bytes,
    /// and Time values within one day.
    fn arbitrary_storage(
        self,
        u: &mut Unstructured<'_>,
        ext_dtype: &ExtDTypeRef,
        len: usize,
    ) -> arbitrary::Result<ArrayRef> {
        let dtype = ext_dtype.storage_dtype();
        let storage = match self {
            Self::Time => arbitrary_time_storage(u, *ext_dtype.metadata::<Time>(), dtype, len)?,
            Self::Json => {
                let text = u.arbitrary::<i64>()?.to_string();
                let values =
                    VarBinViewArray::from_iter_str(std::iter::repeat_n(text, len)).into_array();

                values
                    .cast(dtype.clone())
                    .vortex_expect("JSON storage only changes the nullability of UTF-8 values")
            }
            Self::WellKnownBinary => {
                // WKB encodes this XY point with a little-endian marker and geometry type 1.
                let mut bytes = vec![1u8];
                bytes.extend_from_slice(&1u32.to_le_bytes());
                bytes.extend_from_slice(&0.0f64.to_le_bytes());
                bytes.extend_from_slice(&1.0f64.to_le_bytes());
                let values =
                    VarBinViewArray::from_iter_bin(std::iter::repeat_n(bytes, len)).into_array();

                values
                    .cast(dtype.clone())
                    .vortex_expect("WKB storage only changes the nullability of binary values")
            }
            _ => arbitrary_array(u, dtype.clone(), len..=len)?,
        };

        Ok(storage)
    }
}

fn arbitrary_array(
    u: &mut Unstructured<'_>,
    dtype: DType,
    len: RangeInclusive<usize>,
) -> arbitrary::Result<ArrayRef> {
    let config = ArbitraryArrayConfig {
        dtype,
        len,
        ..Default::default()
    };

    Ok(ArbitraryArray::arbitrary_with_config(u, &config)?.0)
}

fuzz_target!(|case: ArrowRoundTrip| case.check());
