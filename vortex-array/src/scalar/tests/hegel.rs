// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Hegel property tests for [`Scalar`] proto roundtrips, casting, decimal coherence, and
//! `Eq`/`PartialOrd`/`Hash` laws.

use std::cmp::Ordering;
use std::hash::DefaultHasher;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::Canonical;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::ConstantArray;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::DecimalType;
use crate::dtype::NativeDecimalType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;
use crate::dtype::generate::draw_ptype;
use crate::dtype::half::f16;
use crate::dtype::i256;
use crate::dtype::session::DTypeSession;
use crate::dtype::session::DTypeSessionExt;
use crate::scalar::DecimalValue;
use crate::scalar::PValue;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;

/// Simple test extension dtype backed by `i32` with a `u8` tag metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct TestTagExt;

impl ExtVTable for TestTagExt {
    type Metadata = u8;
    type StoredMetadata = u8;
    type NativeValue<'a> = i32;

    #[expect(clippy::disallowed_methods, reason = "test-only extension id")]
    fn id(&self) -> ExtId {
        ExtId::new("vortex.test.tag")
    }

    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![*metadata])
    }

    fn deserialize_metadata(&self, data: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(data.first().copied().unwrap_or(0))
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
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        storage_value
            .as_primitive()
            .as_i32()
            .ok_or_else(|| vortex_error::vortex_err!("expected i32 storage value"))
    }
}

static PROTO_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<DTypeSession>();
    session.dtypes().register(TestTagExt);
    session
});

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn draw_decimal_dtype(tc: &TestCase) -> DecimalDType {
    let precision = tc.draw(gs::integers::<u8>().min_value(1).max_value(76));
    let scale = tc.draw(
        gs::integers::<i8>()
            .min_value(-128)
            .max_value(precision.cast_signed()),
    );
    DecimalDType::new(precision, scale)
}

fn draw_ext_dtype(tc: &TestCase, nullability: Nullability) -> DType {
    let tag = tc.draw(gs::integers::<u8>().max_value(3));
    DType::Extension(
        ExtDType::<TestTagExt>::try_new(tag, nullability)
            .vortex_expect("valid test extension dtype")
            .erased(),
    )
}

/// Draws a [`DType`] suited for nested [`Scalar`] property tests.
pub(crate) fn draw_scalar_dtype(
    tc: &TestCase,
    depth: u8,
    include_variant_and_union: bool,
) -> DType {
    let leaf_kinds = if include_variant_and_union { 9 } else { 7 };
    let container_kinds = if include_variant_and_union { 5 } else { 4 };
    let max_kind = if depth == 0 {
        leaf_kinds - 1
    } else {
        leaf_kinds + container_kinds - 1
    };
    let nullability = Nullability::from(tc.draw(gs::booleans()));
    let child = || draw_scalar_dtype(tc, depth - 1, include_variant_and_union);

    match tc.draw(gs::integers::<u8>().max_value(max_kind)) {
        0 => DType::Null,
        1 => DType::Bool(nullability),
        2 => DType::Primitive(draw_ptype(tc), nullability),
        3 => DType::Decimal(draw_decimal_dtype(tc), nullability),
        4 => DType::Utf8(nullability),
        5 => DType::Binary(nullability),
        6 => draw_ext_dtype(tc, nullability),
        7 if include_variant_and_union => DType::Variant(nullability),
        8 if include_variant_and_union => {
            DType::FixedSizeBinary(tc.draw(gs::integers::<u32>().max_value(16)), nullability)
        }
        k => {
            let container = k - leaf_kinds;
            match container {
                0 => DType::List(Arc::new(child()), nullability),
                1 => {
                    let size = tc.draw(gs::integers::<u32>().max_value(4));
                    DType::FixedSizeList(Arc::new(child()), size, nullability)
                }
                2 => {
                    let width = tc.draw(gs::integers::<usize>().max_value(3));
                    let names = ["a", "b", "c"];
                    DType::struct_(
                        (0..width).map(|_| {
                            let name =
                                names[tc.draw(gs::integers::<usize>().max_value(names.len() - 1))];
                            (name, child())
                        }),
                        nullability,
                    )
                }
                3 => {
                    let key_dtype = if tc.draw(gs::booleans()) {
                        DType::Primitive(draw_ptype(tc), Nullability::NonNullable)
                    } else {
                        DType::Utf8(Nullability::NonNullable)
                    };
                    DType::map(key_dtype, child(), tc.draw(gs::booleans()), nullability)
                        .vortex_expect("map keys are non-nullable")
                }
                _ => {
                    let width = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
                    DType::Union(
                        UnionVariants::new(
                            (0..width).map(|i| format!("v{i}")).collect(),
                            (0..width).map(|_| child()).collect(),
                        )
                        .vortex_expect("union variants are distinct"),
                        nullability,
                    )
                }
            }
        }
    }
}

fn draw_f16(tc: &TestCase) -> f16 {
    match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => f16::from_f32(0.0),
        1 => f16::from_f32(-0.0),
        2 => f16::NAN,
        3 => f16::from_bits(f16::NAN.to_bits() | 0x8000),
        4 => f16::INFINITY,
        5 => f16::NEG_INFINITY,
        6 => f16::from_f32(1.5),
        _ => f16::from_bits(tc.draw(gs::integers::<u16>())),
    }
}

fn draw_f32(tc: &TestCase) -> f32 {
    match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => 0.0f32,
        1 => -0.0f32,
        2 => f32::NAN,
        3 => f32::from_bits(f32::NAN.to_bits() | 0x8000_0000),
        4 => f32::INFINITY,
        5 => f32::NEG_INFINITY,
        6 => f32::MIN_POSITIVE,
        _ => f32::from_bits(tc.draw(gs::integers::<u32>())),
    }
}

fn draw_f64(tc: &TestCase) -> f64 {
    match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => 0.0f64,
        1 => -0.0f64,
        2 => f64::NAN,
        3 => f64::from_bits(f64::NAN.to_bits() | 0x8000_0000_0000_0000),
        4 => f64::INFINITY,
        5 => f64::NEG_INFINITY,
        6 => f64::MIN_POSITIVE,
        _ => f64::from_bits(tc.draw(gs::integers::<u64>())),
    }
}

fn draw_pvalue(tc: &TestCase, ptype: PType) -> PValue {
    match ptype {
        PType::U8 => PValue::U8(tc.draw(gs::integers::<u8>())),
        PType::U16 => PValue::U16(tc.draw(gs::integers::<u16>())),
        PType::U32 => PValue::U32(tc.draw(gs::integers::<u32>())),
        PType::U64 => PValue::U64(tc.draw(gs::integers::<u64>())),
        PType::I8 => PValue::I8(tc.draw(gs::integers::<i8>())),
        PType::I16 => PValue::I16(tc.draw(gs::integers::<i16>())),
        PType::I32 => PValue::I32(tc.draw(gs::integers::<i32>())),
        PType::I64 => PValue::I64(tc.draw(gs::integers::<i64>())),
        PType::F16 => PValue::F16(draw_f16(tc)),
        PType::F32 => PValue::F32(draw_f32(tc)),
        PType::F64 => PValue::F64(draw_f64(tc)),
    }
}

fn widen_decimal_value(tc: &TestCase, val: DecimalValue) -> DecimalValue {
    if !tc.draw(gs::booleans()) {
        return val;
    }
    let (v, min_tier) = match val {
        DecimalValue::I8(x) => (i128::from(x), 0u8),
        DecimalValue::I16(x) => (i128::from(x), 1),
        DecimalValue::I32(x) => (i128::from(x), 2),
        DecimalValue::I64(x) => (i128::from(x), 3),
        DecimalValue::I128(x) => (x, 4),
        DecimalValue::I256(_) => return val,
    };
    match tc.draw(gs::integers::<u8>().min_value(min_tier).max_value(5)) {
        0 => DecimalValue::I8(i8::try_from(v).vortex_expect("fits in i8")),
        1 => DecimalValue::I16(i16::try_from(v).vortex_expect("fits in i16")),
        2 => DecimalValue::I32(i32::try_from(v).vortex_expect("fits in i32")),
        3 => DecimalValue::I64(i64::try_from(v).vortex_expect("fits in i64")),
        4 => DecimalValue::I128(v),
        _ => DecimalValue::I256(i256::from_i128(v)),
    }
}

fn draw_decimal_value(tc: &TestCase, decimal_dtype: DecimalDType) -> DecimalValue {
    let p = decimal_dtype.precision() as usize;
    let canonical = match decimal_dtype.canonical_values_type() {
        DecimalType::I8 => DecimalValue::I8(
            tc.draw(
                gs::integers::<i8>()
                    .min_value(i8::MIN_BY_PRECISION[p])
                    .max_value(i8::MAX_BY_PRECISION[p]),
            ),
        ),
        DecimalType::I16 => DecimalValue::I16(
            tc.draw(
                gs::integers::<i16>()
                    .min_value(i16::MIN_BY_PRECISION[p])
                    .max_value(i16::MAX_BY_PRECISION[p]),
            ),
        ),
        DecimalType::I32 => DecimalValue::I32(
            tc.draw(
                gs::integers::<i32>()
                    .min_value(i32::MIN_BY_PRECISION[p])
                    .max_value(i32::MAX_BY_PRECISION[p]),
            ),
        ),
        DecimalType::I64 => DecimalValue::I64(
            tc.draw(
                gs::integers::<i64>()
                    .min_value(i64::MIN_BY_PRECISION[p])
                    .max_value(i64::MAX_BY_PRECISION[p]),
            ),
        ),
        DecimalType::I128 => DecimalValue::I128(
            tc.draw(
                gs::integers::<i128>()
                    .min_value(i128::MIN_BY_PRECISION[p])
                    .max_value(i128::MAX_BY_PRECISION[p]),
            ),
        ),
        DecimalType::I256 => {
            let min = i256::MIN_BY_PRECISION[p];
            let max = i256::MAX_BY_PRECISION[p];
            let val = match tc.draw(gs::integers::<u8>().max_value(4)) {
                0 => i256::ZERO,
                1 => min,
                2 => max,
                3 => i256::from_i128(tc.draw(gs::integers::<i128>())),
                _ => {
                    let hi = tc.draw(gs::integers::<i128>());
                    let lo = tc.draw(gs::integers::<u128>());
                    i256::from_parts(lo, hi).clamp(min, max)
                }
            };
            DecimalValue::I256(val)
        }
    };
    widen_decimal_value(tc, canonical)
}

fn draw_variant_inner(tc: &TestCase, allow_nested_variant: bool) -> Scalar {
    let inner_dtype = if allow_nested_variant && tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        DType::Variant(Nullability::from(tc.draw(gs::booleans())))
    } else {
        draw_scalar_dtype(tc, 1, false)
    };
    let inner = draw_scalar_with_variant_depth(tc, &inner_dtype, false);
    if inner.is_null() {
        Scalar::null(DType::Null)
    } else {
        inner
    }
}

pub(crate) fn draw_scalar(tc: &TestCase, dtype: &DType) -> Scalar {
    draw_scalar_with_variant_depth(tc, dtype, true)
}

fn draw_scalar_with_variant_depth(
    tc: &TestCase,
    dtype: &DType,
    allow_nested_variant: bool,
) -> Scalar {
    if dtype.is_nullable() && tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        return Scalar::null(dtype.clone());
    }

    match dtype {
        DType::Null => Scalar::null(DType::Null),
        DType::Bool(n) => Scalar::bool(tc.draw(gs::booleans()), *n),
        DType::Primitive(p, n) => Scalar::primitive_value(draw_pvalue(tc, *p), *p, *n),
        DType::Decimal(d, n) => Scalar::decimal(draw_decimal_value(tc, *d), *d, *n),
        DType::Utf8(n) => Scalar::utf8(tc.draw(gs::text().max_size(24)), *n),
        DType::Binary(n) => Scalar::binary(tc.draw(gs::binary().max_size(24)), *n),
        DType::Variant(n) => {
            let s = Scalar::variant(draw_variant_inner(tc, allow_nested_variant));
            if *n == Nullability::Nullable {
                s.into_nullable()
            } else {
                s
            }
        }
        DType::Extension(ext) => {
            let storage = Scalar::primitive(
                tc.draw(gs::integers::<i32>()),
                ext.storage_dtype().nullability(),
            );
            Scalar::extension_ref(ext.clone(), storage)
        }
        DType::List(elem, n) => {
            let len = tc.draw(gs::integers::<usize>().max_value(4));
            let elems = (0..len).map(|_| draw_scalar(tc, elem)).collect();
            Scalar::list(Arc::clone(elem), elems, *n)
        }
        DType::FixedSizeList(elem, size, n) => {
            let elems = (0..*size).map(|_| draw_scalar(tc, elem)).collect();
            Scalar::fixed_size_list(Arc::clone(elem), elems, *n)
        }
        DType::Struct(fields, n) => {
            let values: Vec<_> = fields.fields().map(|f| draw_scalar(tc, &f)).collect();
            Scalar::struct_(DType::Struct(fields.clone(), *n), values)
        }
        DType::Map(map, n) => {
            let len = tc.draw(gs::integers::<usize>().max_value(3));
            let key_dtype = map.key_dtype();
            let val_dtype = map.value_dtype();
            let pairs: Vec<_> = (0..len)
                .map(|_| (draw_scalar(tc, &key_dtype), draw_scalar(tc, &val_dtype)))
                .collect();
            Scalar::map(DType::Map(map.clone(), *n), pairs)
        }
        DType::Union(variants, n) => {
            let idx = tc.draw(gs::integers::<usize>().max_value(variants.len() - 1));
            let child_dtype = variants
                .variant_by_index(idx)
                .vortex_expect("valid union variant index");
            let child = draw_scalar(tc, &child_dtype);
            Scalar::union(
                variants.clone(),
                variants.child_index_to_tag(idx),
                child,
                *n,
            )
            .vortex_expect("valid union scalar")
        }
        DType::FixedSizeBinary(size, n) => {
            let bytes = tc.draw(
                gs::binary()
                    .min_size(*size as usize)
                    .max_size(*size as usize),
            );
            Scalar::fixed_size_binary(bytes, *n)
        }
    }
}

/// Mutates a [`DType`] into a plausible cast target (or draws a fresh target) to exercise both
/// valid and invalid casts in [`hegel_scalar_cast_matches_constant_array_cast`].
fn draw_cast_target(tc: &TestCase, source: &DType) -> DType {
    match tc.draw(gs::integers::<u8>().max_value(4)) {
        // Same dtype with flipped nullability (Null is always nullable)
        0 if !matches!(source, DType::Null) => {
            source.with_nullability(Nullability::from(!source.is_nullable()))
        }
        // Related cast target by kind
        1 => {
            let n = Nullability::from(tc.draw(gs::booleans()));
            match source {
                DType::Primitive(..) | DType::Bool(_) => {
                    if tc.draw(gs::booleans()) {
                        DType::Primitive(draw_ptype(tc), n)
                    } else {
                        DType::Decimal(draw_decimal_dtype(tc), n)
                    }
                }
                DType::Decimal(..) => {
                    if tc.draw(gs::booleans()) {
                        DType::Decimal(draw_decimal_dtype(tc), n)
                    } else {
                        DType::Primitive(draw_ptype(tc), n)
                    }
                }
                DType::List(elem, _) => {
                    let target_elem = Arc::new(draw_cast_target(tc, elem));
                    if tc.draw(gs::booleans()) {
                        DType::List(target_elem, n)
                    } else {
                        DType::FixedSizeList(
                            target_elem,
                            tc.draw(gs::integers::<u32>().max_value(4)),
                            n,
                        )
                    }
                }
                DType::FixedSizeList(elem, size, _) => {
                    let target_elem = Arc::new(draw_cast_target(tc, elem));
                    if tc.draw(gs::booleans()) {
                        DType::List(target_elem, n)
                    } else {
                        let new_size = if tc.draw(gs::booleans()) {
                            *size
                        } else {
                            tc.draw(gs::integers::<u32>().max_value(4))
                        };
                        DType::FixedSizeList(target_elem, new_size, n)
                    }
                }
                DType::Struct(fields, _) => {
                    let mut target_fields: Vec<_> = fields
                        .names()
                        .iter()
                        .zip(fields.fields())
                        .map(|(name, f)| (name.clone(), draw_cast_target(tc, &f)))
                        .collect();
                    match tc.draw(gs::integers::<u8>().max_value(5)) {
                        0 => {}
                        1 => target_fields.reverse(),
                        2 => {
                            target_fields.pop();
                        }
                        3 => {
                            let extra_dtype = draw_scalar_dtype(tc, 0, false);
                            target_fields.push(("extra".into(), extra_dtype));
                        }
                        4 if !target_fields.is_empty() => {
                            // Rename a field in place (same field count, different name).
                            let idx =
                                tc.draw(gs::integers::<usize>().max_value(target_fields.len() - 1));
                            target_fields[idx].0 = "renamed".into();
                        }
                        _ => {
                            // Duplicate an existing field name to exercise occurrence matching.
                            let dup_name = target_fields
                                .first()
                                .map(|(name, _)| name.clone())
                                .unwrap_or_else(|| "a".into());
                            let extra_dtype = draw_scalar_dtype(tc, 0, false);
                            target_fields.push((dup_name, extra_dtype));
                        }
                    }
                    DType::struct_(target_fields, n)
                }
                DType::Map(map, _) => {
                    let key_candidate = draw_cast_target(tc, &map.key_dtype());
                    let key = if matches!(key_candidate, DType::Null) {
                        map.key_dtype()
                    } else {
                        key_candidate.as_nonnullable()
                    };
                    let val = draw_cast_target(tc, &map.value_dtype());
                    DType::map(key, val, tc.draw(gs::booleans()), n)
                        .vortex_expect("non-nullable map key")
                }
                DType::Extension(ext) => {
                    if tc.draw(gs::booleans()) {
                        ext.storage_dtype().with_nullability(n)
                    } else {
                        draw_ext_dtype(tc, n)
                    }
                }
                _ => draw_scalar_dtype(tc, 1, false),
            }
        }
        // Arbitrary fresh dtype
        _ => draw_scalar_dtype(tc, 1, false),
    }
}

#[hegel::test(test_cases = 50)]
fn hegel_proto_roundtrip(tc: TestCase) {
    let depth = tc.draw(gs::integers::<u8>().max_value(2));
    let dtype = draw_scalar_dtype(&tc, depth, true);
    let scalar = draw_scalar(&tc, &dtype);

    let pb = scalar.to_proto().vortex_expect("Scalar::to_proto");
    let roundtripped = Scalar::from_proto(&pb, &PROTO_SESSION).vortex_expect("Scalar::from_proto");
    assert_eq!(roundtripped.dtype(), scalar.dtype());
    assert_eq!(roundtripped, scalar);
    assert_eq!(hash_of(&roundtripped), hash_of(&scalar));

    // Also exercise direct ScalarValue::to_proto / from_proto.
    let pb_val = ScalarValue::to_proto(scalar.value());
    let val_back = ScalarValue::from_proto(&pb_val, &dtype, &PROTO_SESSION)
        .vortex_expect("ScalarValue::from_proto");
    let reconstructed =
        Scalar::try_new(dtype, val_back).vortex_expect("reconstruct scalar from proto value");
    assert_eq!(reconstructed, scalar);
}

#[hegel::test(test_cases = 50)]
fn hegel_scalar_cast_matches_constant_array_cast(tc: TestCase) {
    let depth = tc.draw(gs::integers::<u8>().max_value(2));
    // Bias roughly a third of cases toward structs so renamed, reordered, and repeated field names
    // are reliably exercised within the 50-case budget.
    let dtype = if tc.draw(gs::integers::<u8>().max_value(2)) == 0 {
        let nullability = Nullability::from(tc.draw(gs::booleans()));
        let width = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let names = ["a", "b", "c"];
        DType::struct_(
            (0..width).map(|_| {
                let name = names[tc.draw(gs::integers::<usize>().max_value(names.len() - 1))];
                (name, draw_scalar_dtype(&tc, depth.saturating_sub(1), false))
            }),
            nullability,
        )
    } else {
        draw_scalar_dtype(&tc, depth, false)
    };
    let scalar = draw_scalar(&tc, &dtype);
    let target = draw_cast_target(&tc, &dtype);

    let mut ctx = PROTO_SESSION.create_execution_ctx();
    let scalar_res = scalar.cast(&target);
    let const_res = ConstantArray::new(scalar.clone(), 1)
        .into_array()
        .cast(target.clone())
        .and_then(|arr| arr.execute::<Canonical>(&mut ctx))
        .and_then(|c| c.into_array().execute_scalar(0, &mut ctx));

    match (&scalar_res, &const_res) {
        (Ok(s), Ok(a)) => {
            assert_eq!(
                s.dtype(),
                a.dtype(),
                "ConstantArray dtype mismatch casting {scalar:?} to {target}"
            );
            assert_eq!(
                s, a,
                "ConstantArray value mismatch casting {scalar:?} to {target}"
            );
        }
        (Err(_), Err(_)) => {}
        (Ok(s), Err(err)) => panic!(
            "Scalar::cast succeeded ({s:?}) while ConstantArray::cast failed ({err}) for {scalar:?} -> {target}"
        ),
        (Err(err), Ok(a)) => panic!(
            "Scalar::cast failed ({err}) while ConstantArray::cast succeeded ({a:?}) for {scalar:?} -> {target}"
        ),
    }

    let canon_res = ConstantArray::new(scalar.clone(), 1)
        .into_array()
        .execute::<Canonical>(&mut ctx)
        .and_then(|c| c.into_array().cast(target.clone()))
        .and_then(|arr| arr.execute::<Canonical>(&mut ctx))
        .and_then(|c| c.into_array().execute_scalar(0, &mut ctx));
    match (&scalar_res, &canon_res) {
        (Ok(s), Ok(a)) => {
            assert_eq!(
                s.dtype(),
                a.dtype(),
                "Canonical dtype mismatch casting {scalar:?} to {target}"
            );
            assert_eq!(
                s, a,
                "Canonical value mismatch casting {scalar:?} to {target}"
            );
        }
        (Err(_), Err(_)) => {}
        (Ok(s), Err(err)) => {
            // Known cases where Scalar::cast is intentionally more permissive than Canonical::cast:
            // 1. Typed nulls & empty collections: Scalar::cast skips casting inner values when a
            //    scalar is null or an empty List/FixedSizeList/Map, whereas Canonical::cast
            //    requires a CastKernel and casts inner child arrays even when empty/all-null.
            //    Struct added-non-nullable-field errors are NEVER ignored here.
            // 2. List <-> FixedSizeList: ListScalar::cast converts between them, while
            //    Canonical::cast has no CastKernel between ListView and FixedSizeList.
            // 3. Decimal <-> Primitive: DecimalScalar/PrimitiveScalar support numeric casts that
            //    Canonical::cast has no CastKernel for.
            let is_added_nonnull_field_err = err
                .to_string()
                .contains("CAST for struct only supports added nullable fields");
            let is_known_exception = !is_added_nonnull_field_err
                && (has_empty_collection_or_null_in_cast(&scalar, &target)
                    || contains_known_canonical_cast_gap(scalar.dtype(), &target));
            assert!(
                is_known_exception,
                "Scalar::cast succeeded ({s:?}) while Canonical::cast failed ({err}) for {scalar:?} -> {target}"
            );
        }
        (Err(err), Ok(a)) => panic!(
            "Scalar::cast failed ({err}) while Canonical::cast succeeded ({a:?}) for {scalar:?} -> {target}"
        ),
    }
}

fn has_empty_collection_or_null_in_cast(scalar: &Scalar, target: &DType) -> bool {
    if scalar.is_null() {
        return true;
    }
    match (scalar.dtype(), target) {
        (DType::List(..) | DType::FixedSizeList(..), DType::List(elem_target, _))
        | (DType::List(..) | DType::FixedSizeList(..), DType::FixedSizeList(elem_target, ..)) => {
            let list = scalar.as_list();
            list.is_empty()
                || list.elements().is_some_and(|elems| {
                    elems
                        .iter()
                        .any(|elem| has_empty_collection_or_null_in_cast(elem, elem_target))
                })
        }
        (DType::Struct(src_fields, _), DType::Struct(dst_fields, _)) => {
            let st = scalar.as_struct();
            if src_fields.names() == dst_fields.names() {
                st.fields_iter().is_some_and(|fields| {
                    fields
                        .zip(dst_fields.fields())
                        .any(|(f, dst_dt)| has_empty_collection_or_null_in_cast(&f, &dst_dt))
                })
            } else {
                crate::scalar::map_struct_cast_fields(src_fields, dst_fields)
                    .into_iter()
                    .zip(dst_fields.fields())
                    .any(|(src_idx, dst_dt)| {
                        src_idx.is_some_and(|i| {
                            st.field_by_idx(i)
                                .is_some_and(|f| has_empty_collection_or_null_in_cast(&f, &dst_dt))
                        })
                    })
            }
        }
        (DType::Map(..), DType::Map(dst_map, _)) => {
            let map = scalar.as_map();
            map.is_empty()
                || map.entries().any(|(k, v)| {
                    has_empty_collection_or_null_in_cast(&k, &dst_map.key_dtype())
                        || has_empty_collection_or_null_in_cast(&v, &dst_map.value_dtype())
                })
        }
        _ => false,
    }
}

fn contains_known_canonical_cast_gap(source: &DType, target: &DType) -> bool {
    match (source, target) {
        (DType::FixedSizeList(..), DType::List(..))
        | (DType::List(..), DType::FixedSizeList(..))
        | (DType::Decimal(..), DType::Primitive(PType::F16 | PType::F32, _))
        | (DType::Primitive(..), DType::Decimal(..)) => true,
        (DType::List(a, _), DType::List(b, _))
        | (DType::FixedSizeList(a, ..), DType::FixedSizeList(b, ..)) => {
            contains_known_canonical_cast_gap(a, b)
        }
        (DType::Struct(a, _), DType::Struct(b, _)) => {
            if a.names() == b.names() {
                a.fields()
                    .zip(b.fields())
                    .any(|(ta, tb)| contains_known_canonical_cast_gap(&ta, &tb))
            } else {
                crate::scalar::map_struct_cast_fields(a, b)
                    .into_iter()
                    .zip(b.fields())
                    .any(|(src_idx, tb)| {
                        src_idx.is_some_and(|i| {
                            contains_known_canonical_cast_gap(
                                &a.field_by_index(i).vortex_expect("valid field"),
                                &tb,
                            )
                        })
                    })
            }
        }
        (DType::Map(a, _), DType::Map(b, _)) => {
            contains_known_canonical_cast_gap(&a.key_dtype(), &b.key_dtype())
                || contains_known_canonical_cast_gap(&a.value_dtype(), &b.value_dtype())
        }
        _ => false,
    }
}

fn draw_multi_width_i128(tc: &TestCase) -> i128 {
    match tc.draw(gs::integers::<u8>().max_value(4)) {
        0 => i128::from(tc.draw(gs::integers::<i8>())),
        1 => i128::from(tc.draw(gs::integers::<i16>())),
        2 => i128::from(tc.draw(gs::integers::<i32>())),
        3 => i128::from(tc.draw(gs::integers::<i64>())),
        _ => tc.draw(gs::integers::<i128>()),
    }
}

#[hegel::test(test_cases = 50)]
fn hegel_decimal_value_eq_ord_hash_across_widths(tc: TestCase) {
    let v1 = draw_multi_width_i128(&tc);
    let v2 = draw_multi_width_i128(&tc);

    let reps = |v: i128| -> Vec<DecimalValue> {
        let mut out = vec![
            DecimalValue::I128(v),
            DecimalValue::I256(i256::from_i128(v)),
        ];
        if let Ok(x) = i64::try_from(v) {
            out.push(DecimalValue::I64(x));
        }
        if let Ok(x) = i32::try_from(v) {
            out.push(DecimalValue::I32(x));
        }
        if let Ok(x) = i16::try_from(v) {
            out.push(DecimalValue::I16(x));
        }
        if let Ok(x) = i8::try_from(v) {
            out.push(DecimalValue::I8(x));
        }
        out
    };

    let reps1 = reps(v1);
    let reps2 = reps(v2);

    for a in &reps1 {
        for b in &reps1 {
            assert_eq!(a, b);
            assert_eq!(a.partial_cmp(b), Some(Ordering::Equal));
            assert_eq!(hash_of(a), hash_of(b));
        }
    }

    let expected_ord = Some(v1.cmp(&v2));
    for a in &reps1 {
        for b in &reps2 {
            assert_eq!(a.partial_cmp(b), expected_ord);
            assert_eq!(a == b, expected_ord == Some(Ordering::Equal));
            if a == b {
                assert_eq!(hash_of(a), hash_of(b));
            }
        }
    }
}

fn contains_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::List(e, _) | DType::FixedSizeList(e, ..) => contains_variant(e),
        DType::Struct(fields, _) => fields.fields().any(|f| contains_variant(&f)),
        DType::Map(m, _) => contains_variant(&m.key_dtype()) || contains_variant(&m.value_dtype()),
        DType::Union(u, _) => u.variants().any(|v| contains_variant(&v)),
        DType::Extension(e) => contains_variant(e.storage_dtype()),
        _ => false,
    }
}

fn make_nested_nullable(dtype: &DType) -> DType {
    match dtype {
        DType::List(elem, nullability) => DType::List(
            Arc::new(make_nested_nullable(elem).as_nullable()),
            *nullability,
        ),
        DType::FixedSizeList(elem, size, nullability) => DType::FixedSizeList(
            Arc::new(make_nested_nullable(elem).as_nullable()),
            *size,
            *nullability,
        ),
        DType::Struct(fields, n) => DType::struct_(
            fields
                .names()
                .iter()
                .zip(fields.fields())
                .map(|(name, f)| (name.clone(), make_nested_nullable(&f).as_nullable())),
            *n,
        ),
        DType::Map(m, n) => DType::map(
            m.key_dtype(),
            make_nested_nullable(&m.value_dtype()).as_nullable(),
            m.keys_sorted(),
            *n,
        )
        .vortex_expect("valid map dtype"),
        DType::Union(u, n) => DType::Union(
            UnionVariants::new(
                u.names().clone(),
                u.variants()
                    .map(|v| make_nested_nullable(&v).as_nullable())
                    .collect(),
            )
            .vortex_expect("valid union variants"),
            *n,
        ),
        _ => dtype.clone(),
    }
}

#[hegel::test(test_cases = 50)]
fn hegel_eq_ord_hash_and_nullability_laws(tc: TestCase) {
    let depth = tc.draw(gs::integers::<u8>().max_value(2));
    let dtype = draw_scalar_dtype(&tc, depth, true);
    let a = draw_scalar(&tc, &dtype);
    let b = draw_scalar(&tc, &dtype);

    // Reflexivity and into_parts/try_new roundtrip
    assert_eq!(a, a);
    if !contains_variant(&dtype) {
        assert_eq!(a.partial_cmp(&a), Some(Ordering::Equal));
    }
    let (d, v) = a.clone().into_parts();
    assert_eq!(Scalar::try_new(d, v).vortex_expect("try_new roundtrip"), a);

    // Symmetry and Eq/Hash/PartialOrd coherence
    assert_eq!(a == b, b == a);
    if a == b {
        assert_eq!(hash_of(&a), hash_of(&b));
        if !contains_variant(&dtype) {
            assert_eq!(a.partial_cmp(&b), Some(Ordering::Equal));
        }
    }
    if let Some(ord) = a.partial_cmp(&b) {
        assert_eq!(b.partial_cmp(&a), Some(ord.reverse()));
        assert_eq!(ord == Ordering::Equal, a == b);
    }

    // Nullability invariance (top-level and nested) and null-orders-first law
    let a_nullable = a.clone().into_nullable();
    assert_eq!(a_nullable.dtype(), &dtype.as_nullable());
    assert_eq!(a, a_nullable);
    assert_eq!(hash_of(&a), hash_of(&a_nullable));
    if !contains_variant(&dtype) {
        assert_eq!(a.partial_cmp(&a_nullable), Some(Ordering::Equal));
    }
    // Also check typed-view Eq/Hash nullability consistency (Decimal, Binary/FixedSizeBinary, List, Ext).
    match &dtype {
        DType::Decimal(..) => {
            assert_eq!(a.as_decimal(), a_nullable.as_decimal());
            assert_eq!(hash_of(&a.as_decimal()), hash_of(&a_nullable.as_decimal()));
        }
        DType::Binary(_) | DType::FixedSizeBinary(..) => {
            assert_eq!(a.as_binary(), a_nullable.as_binary());
            assert_eq!(hash_of(&a.as_binary()), hash_of(&a_nullable.as_binary()));
        }
        DType::List(..) | DType::FixedSizeList(..) => {
            assert_eq!(a.as_list(), a_nullable.as_list());
            assert_eq!(hash_of(&a.as_list()), hash_of(&a_nullable.as_list()));
        }
        DType::Extension(_) => {
            assert_eq!(a.as_extension(), a_nullable.as_extension());
            assert_eq!(
                hash_of(&a.as_extension()),
                hash_of(&a_nullable.as_extension())
            );
        }
        _ => {}
    }
    // Exercise FixedSizeBinary <-> Binary valid and wrong-width scalar casts.
    if let DType::FixedSizeBinary(size, n) = dtype {
        let to_bin = a
            .cast(&DType::Binary(n))
            .vortex_expect("FixedSizeBinary -> Binary cast");
        assert_eq!(to_bin.dtype(), &DType::Binary(n));
        let back = to_bin
            .cast(&DType::FixedSizeBinary(size, n))
            .vortex_expect("Binary -> matching FixedSizeBinary cast");
        assert_eq!(back, a);
        let wrong_width = DType::FixedSizeBinary(size.saturating_add(1), n);
        if a.is_null() {
            assert_eq!(
                to_bin
                    .cast(&wrong_width)
                    .vortex_expect("null Binary -> FixedSizeBinary cast")
                    .dtype(),
                &wrong_width
            );
        } else {
            assert!(to_bin.cast(&wrong_width).is_err());
        }
    }

    let nested_nullable_dtype = make_nested_nullable(&dtype);
    if nested_nullable_dtype != dtype
        && let Ok(a_nested) = Scalar::try_new(nested_nullable_dtype, a.value().cloned())
    {
        assert_eq!(a, a_nested);
        assert_eq!(hash_of(&a), hash_of(&a_nested));
        if !contains_variant(&dtype) {
            assert_eq!(a.partial_cmp(&a_nested), Some(Ordering::Equal));
        }
    }

    if !a.is_null() {
        let null_s = Scalar::null(dtype.as_nullable());
        assert_ne!(null_s, a_nullable);
        assert_eq!(null_s.partial_cmp(&a_nullable), Some(Ordering::Less));
        assert_eq!(a_nullable.partial_cmp(&null_s), Some(Ordering::Greater));
    }
}
