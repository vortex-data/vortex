// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::TemporalArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::extension::datetime::TimeUnit;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::detach_scalar;
use super::is_constant_for_compression;
use crate::CascadingCompressor;
use crate::builtins::FloatDictScheme;
use crate::builtins::IntDictScheme;
use crate::builtins::StringDictScheme;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Constant detection is built into the compressor, so it must work with no schemes at all.
fn empty_compressor() -> CascadingCompressor {
    CascadingCompressor::new(Vec::new())
}

#[test]
fn constant_int_compresses_without_schemes() -> VortexResult<()> {
    let array = PrimitiveArray::new(buffer![7i64; 100], Validity::NonNullable).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn constant_int_with_nulls_compresses_to_masked_constant() -> VortexResult<()> {
    let validity =
        Validity::Array(BoolArray::from_iter((0..100).map(|i| i % 10 != 0)).into_array());
    let array = PrimitiveArray::new(buffer![7i64; 100], validity).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Masked>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn constant_string_compresses_without_schemes() -> VortexResult<()> {
    let array = VarBinViewArray::from_iter_str(std::iter::repeat_n("hello", 100)).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

/// A constant must own its bytes: a slice of the source buffers would keep them all alive.
#[rstest]
#[case::utf8_inlined(VarBinViewArray::from_iter_str(std::iter::repeat_n("short", 1000)))]
#[case::utf8_out_of_line(VarBinViewArray::from_iter_str(std::iter::repeat_n(
    "a constant longer than twelve bytes",
    1000
)))]
#[case::binary_out_of_line(VarBinViewArray::from_iter_bin(std::iter::repeat_n(
    b"a constant longer than twelve bytes",
    1000
)))]
#[case::utf8_nullable(VarBinViewArray::from_iter_nullable_str(
    (0..1000).map(|i| (i % 10 != 0).then_some("a constant longer than twelve bytes"))
))]
fn constant_does_not_alias_source_buffers(#[case] source: VarBinViewArray) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&source.clone().into_array(), &mut ctx)?;
    let constant = if compressed.is::<Masked>() {
        compressed.children()[0].clone()
    } else {
        compressed
    };
    let scalar = constant
        .as_constant()
        .ok_or_else(|| vortex_err!("expected a constant"))?;
    let value: &[u8] = match scalar.value() {
        Some(ScalarValue::Utf8(value)) => value.as_bytes(),
        Some(ScalarValue::Binary(value)) => value.as_slice(),
        other => panic!("unexpected constant value {other:?}"),
    };

    let address = value.as_ptr() as usize;
    for buffer in std::iter::once(source.views_handle()).chain(source.data_buffers().iter()) {
        let buffer = buffer.as_host().as_slice();
        let start = buffer.as_ptr() as usize;
        vortex_ensure!(
            !(start..start + buffer.len()).contains(&address),
            "the constant points into a buffer of the array it was built from"
        );
    }
    Ok(())
}

#[test]
fn detach_scalar_copies_bytes_nested_in_lists() -> VortexResult<()> {
    let source = ByteBuffer::copy_from(b"....hello, world....");
    let element =
        || BufferString::try_from(source.slice(4..16)).map(|value| Some(ScalarValue::Utf8(value)));
    let scalar = Scalar::try_new(
        DType::FixedSizeList(
            Arc::new(DType::Utf8(Nullability::NonNullable)),
            2,
            Nullability::NonNullable,
        ),
        Some(ScalarValue::Tuple(vec![element()?, element()?])),
    )?;

    let detached = detach_scalar(scalar.clone());

    assert_eq!(detached, scalar);
    let Some(ScalarValue::Tuple(elements)) = detached.value() else {
        panic!("expected a tuple value");
    };
    let source_range = source.as_ptr() as usize..source.as_ptr() as usize + source.len();
    for element in elements {
        let Some(ScalarValue::Utf8(value)) = element else {
            panic!("expected a string element");
        };
        vortex_ensure!(!source_range.contains(&(value.as_ptr() as usize)));
    }
    Ok(())
}

#[test]
fn constant_fixed_size_list_of_strings_compresses_to_constant() -> VortexResult<()> {
    let elements = VarBinViewArray::from_iter_str(std::iter::repeat_n(
        "a constant longer than twelve bytes",
        200,
    ));
    let array =
        FixedSizeListArray::new(elements.into_array(), 2, Validity::NonNullable, 100).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn constant_bool_compresses_without_schemes() -> VortexResult<()> {
    let array = BoolArray::from_iter(std::iter::repeat_n(true, 100)).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn constant_decimal_compresses_without_schemes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = DecimalArray::new(
        buffer![123_456i128; 100],
        DecimalDType::new(20, 2),
        Validity::NonNullable,
        &mut ctx,
    )
    .into_array();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn constant_timestamp_compresses_without_schemes() -> VortexResult<()> {
    let ts = PrimitiveArray::from_iter(std::iter::repeat_n(1_704_067_200_000i64, 100));
    let array =
        TemporalArray::new_timestamp(ts.into_array(), TimeUnit::Milliseconds, None).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[rstest]
#[case::u8(PrimitiveArray::new(buffer![3u8; 1000], Validity::NonNullable).into_array())]
#[case::u32(PrimitiveArray::new(buffer![42u32; 1000], Validity::NonNullable).into_array())]
#[case::f64(PrimitiveArray::new(buffer![1.5f64; 1000], Validity::NonNullable).into_array())]
#[case::bool(BoolArray::from_iter(std::iter::repeat_n(false, 1000)).into_array())]
#[case::utf8(VarBinViewArray::from_iter_str(std::iter::repeat_n("abc", 1000)).into_array())]
#[case::decimal(
    DecimalArray::new(buffer![5i64; 1000], DecimalDType::new(10, 2), Validity::NonNullable, &mut SESSION.create_execution_ctx())
        .into_array()
)]
fn constant_compresses_with_dict_schemes(#[case] array: ArrayRef) -> VortexResult<()> {
    let compressor =
        CascadingCompressor::new(vec![&IntDictScheme, &FloatDictScheme, &StringDictScheme]);
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = compressor.compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn signed_zero_floats_are_not_constant() -> VortexResult<()> {
    let array =
        PrimitiveArray::new(buffer![0.0f64, -0.0, 0.0, -0.0], Validity::NonNullable).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(!compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

/// Every tenth value is null.
fn nulls_every_tenth() -> Validity {
    Validity::Array(BoolArray::from_iter((0..100).map(|i| i % 10 != 0)).into_array())
}

#[test]
fn masked_constant_compresses_to_masked_constant() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arrays = [
        PrimitiveArray::new(buffer![7u32; 100], nulls_every_tenth()).into_array(),
        PrimitiveArray::new(buffer![1.5f64; 100], nulls_every_tenth()).into_array(),
        BoolArray::new(BitBuffer::new_set(100), nulls_every_tenth()).into_array(),
        VarBinViewArray::from_iter_nullable_str((0..100).map(|i| (i % 10 != 0).then_some("abc")))
            .into_array(),
        DecimalArray::new(
            buffer![5i64; 100],
            DecimalDType::new(10, 2),
            nulls_every_tenth(),
            &mut ctx,
        )
        .into_array(),
    ];
    for array in arrays {
        for dictionary in [false, true] {
            let compressor = if dictionary {
                CascadingCompressor::new(vec![&IntDictScheme, &FloatDictScheme, &StringDictScheme])
            } else {
                empty_compressor()
            };
            let compressed = compressor.compress(&array, &mut ctx)?;
            assert!(compressed.is::<Masked>());
            assert!(compressed.children()[0].is::<Constant>());
            assert_arrays_eq!(compressed, &array, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn non_constant_valid_values_are_not_masked_constant() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arrays = [
        PrimitiveArray::new((0..100u32).collect::<Buffer<u32>>(), nulls_every_tenth()).into_array(),
        PrimitiveArray::new(
            (0..100)
                .map(|i| if i % 2 == 0 { 0.0f64 } else { -0.0 })
                .collect::<Buffer<f64>>(),
            nulls_every_tenth(),
        )
        .into_array(),
        PrimitiveArray::new(
            (0..100)
                .map(|i| if i == 5 { f64::NAN } else { 1.5 })
                .collect::<Buffer<f64>>(),
            nulls_every_tenth(),
        )
        .into_array(),
    ];
    for array in arrays {
        let compressed = empty_compressor().compress(&array, &mut ctx)?;
        assert!(!compressed.is::<Masked>());
        assert!(!compressed.is::<Constant>());
        assert_arrays_eq!(compressed, &array, &mut ctx);
    }
    Ok(())
}

#[test]
fn non_constant_int_is_left_canonical_without_schemes() -> VortexResult<()> {
    let array = PrimitiveArray::from_iter(0..100i64).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(!compressed.is::<Constant>());
    assert_eq!(compressed.dtype(), array.dtype());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct FloatExtension;

impl ExtVTable for FloatExtension {
    type Metadata = u8;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = f64;

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    fn id(&self) -> ExtId {
        ExtId::new("test.float")
    }

    fn serialize_metadata(&self, metadata: &u8) -> VortexResult<Vec<u8>> {
        Ok(vec![*metadata])
    }

    fn deserialize_metadata(&self, metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        vortex_ensure!(metadata.len() == 1, "expected one metadata byte");
        Ok(metadata[0])
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &u8) -> DType {
        DType::Primitive(PType::F64, Nullability::NonNullable)
    }

    fn unpack_native<'a>(_dtype: &'a ExtDType<Self>, value: &'a ScalarValue) -> VortexResult<f64> {
        value.as_primitive().cast::<f64>()
    }
}

#[test]
fn nullable_float_bit_patterns() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [
        (1.5, 1.5, true),
        (1.5, f64::NAN, false),
        (f64::NAN, f64::NAN, true),
        (f64::NAN, f64::from_bits(f64::NAN.to_bits() + 1), false),
        (0.0, -0.0, false),
    ];
    for (first, second, constant) in cases {
        for extension in [false, true] {
            for dictionary in [false, true] {
                let storage = PrimitiveArray::new(
                    (0..100)
                        .map(|i| if i == 5 { second } else { first })
                        .collect::<Buffer<_>>(),
                    nulls_every_tenth(),
                )
                .into_array();
                let array = if extension {
                    let dtype =
                        ExtDType::<FloatExtension>::try_new(0, storage.dtype().nullability())?;
                    ExtensionArray::new(dtype.erased(), storage).into_array()
                } else {
                    storage
                };
                let compressor = if dictionary {
                    CascadingCompressor::new(vec![&FloatDictScheme])
                } else {
                    empty_compressor()
                };
                let compressed = compressor.compress(&array, &mut ctx)?;
                assert_arrays_eq!(compressed, &array, &mut ctx);
                assert_eq!(compressed.is::<Masked>(), constant);
                if constant {
                    assert!(compressed.children()[0].is::<Constant>());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extension_with_constant_storage() -> VortexResult<()> {
    let storage = ConstantArray::new(Scalar::from(f64::NAN), 100).into_array();
    let dtype = ExtDType::<FloatExtension>::try_new(0, storage.dtype().nullability())?;
    let array = ExtensionArray::new(dtype.erased(), storage).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    assert!(is_constant_for_compression(&array, true, &mut ctx)?);
    let compressed = empty_compressor().compress(&array, &mut ctx)?;
    assert!(compressed.is::<Constant>());
    assert_arrays_eq!(compressed, array, &mut ctx);
    Ok(())
}

#[test]
fn encoded_storage_constant_detection() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [
        (
            PrimitiveArray::from_option_iter([None, Some(1.5f64), Some(1.5)]).into_array(),
            true,
        ),
        (
            PrimitiveArray::from_option_iter([None, Some(1.5f64), Some(f64::NAN)]).into_array(),
            false,
        ),
        (
            PrimitiveArray::from_option_iter([None, Some(0.0f64), Some(-0.0)]).into_array(),
            false,
        ),
        (
            VarBinViewArray::from_iter_nullable_str([
                None,
                Some("abcdefghijklm"),
                Some("abcdefghijklm"),
            ])
            .into_array(),
            true,
        ),
        (
            VarBinViewArray::from_iter_nullable_str([
                None,
                Some("abcdefghijklA"),
                Some("abcdefghijklB"),
            ])
            .into_array(),
            false,
        ),
        (
            VarBinViewArray::from_iter(
                [None, Some(b"\xffabcdefghijklA"), Some(b"\xffabcdefghijklA")],
                DType::Binary(Nullability::Nullable),
            )
            .into_array(),
            true,
        ),
        (
            VarBinViewArray::from_iter(
                [None, Some(b"\xffabcdefghijklA"), Some(b"\xffabcdefghijklB")],
                DType::Binary(Nullability::Nullable),
            )
            .into_array(),
            false,
        ),
    ];
    let codes = PrimitiveArray::from_iter((0..100u32).map(|i| i % 3)).into_array();
    for (values, constant) in cases {
        let storage = DictArray::try_new(codes.clone(), values)?.into_array();
        let array = if storage.dtype().is_float() {
            let dtype = ExtDType::<FloatExtension>::try_new(0, storage.dtype().nullability())?;
            ExtensionArray::new(dtype.erased(), storage).into_array()
        } else {
            storage
        };
        assert_eq!(
            is_constant_for_compression(&array, true, &mut ctx)?,
            constant
        );
        let compressed = empty_compressor().compress(&array, &mut ctx)?;
        assert_arrays_eq!(compressed, array, &mut ctx);
    }
    Ok(())
}

#[test]
fn string_and_binary_constants() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [
        ("", "", true),
        ("abc", "abc", true),
        ("abcdefghijkl", "abcdefghijkl", true),
        ("abcdefghijklm", "abcdefghijklm", true),
        ("abcdefghijkA", "abcdefghijkB", false),
        ("abcdefghijklA", "abcdefghijklB", false),
        ("Abcdefghijklm", "Bbcdefghijklm", false),
        ("abcdefghijkl", "abcdefghijklm", false),
        ("abc\0defghijkl", "abc\0defghijkl", true),
    ];
    for (first, second, constant) in cases {
        for binary in [false, true] {
            for nullable in [false, true] {
                let nullability = Nullability::from(nullable);
                let dtype = if binary {
                    DType::Binary(nullability)
                } else {
                    DType::Utf8(nullability)
                };
                let array = VarBinViewArray::from_iter(
                    (0..100).map(|i| {
                        if nullable && i % 10 == 0 {
                            None
                        } else {
                            Some(if i == 99 { second } else { first })
                        }
                    }),
                    dtype,
                )
                .into_array();
                assert_eq!(
                    is_constant_for_compression(&array, true, &mut ctx)?,
                    constant
                );
                let compressed =
                    CascadingCompressor::new(vec![&StringDictScheme]).compress(&array, &mut ctx)?;
                assert_arrays_eq!(compressed, &array, &mut ctx);
                if constant {
                    if nullable {
                        assert!(compressed.is::<Masked>());
                        assert!(compressed.children()[0].is::<Constant>());
                    } else {
                        assert!(compressed.is::<Constant>());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn binary_references() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let value = b"\xff\0abcdefghijkl";
    let data = [value.as_slice(), value.as_slice()].concat();
    for (different_offsets, different_buffers) in [(false, false), (true, false), (false, true)] {
        for nullable in [false, true] {
            let views = (0..100)
                .map(|i| {
                    BinaryView::make_view(
                        value,
                        u32::from(different_buffers && i % 2 == 0),
                        if different_offsets && i % 2 == 0 {
                            14
                        } else {
                            0
                        },
                    )
                })
                .collect::<Buffer<_>>();
            let validity = if nullable {
                nulls_every_tenth()
            } else {
                Validity::NonNullable
            };
            let array = VarBinViewArray::try_new(
                views,
                Arc::from([
                    ByteBuffer::from(data.clone()),
                    ByteBuffer::from(data.clone()),
                ]),
                DType::Binary(Nullability::from(nullable)),
                validity,
                &mut ctx,
            )?
            .into_array()
            .slice(1..99)?;
            assert!(is_constant_for_compression(&array, true, &mut ctx)?);
            let compressed = empty_compressor().compress(&array, &mut ctx)?;
            assert_arrays_eq!(compressed, array, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn values_under_nulls_are_ignored() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let arrays = [
        PrimitiveArray::new(
            (0..100)
                .map(|i| if i % 10 == 0 { 99i32 } else { 7 })
                .collect::<Buffer<_>>(),
            nulls_every_tenth(),
        )
        .into_array(),
        BoolArray::new(
            (0..100).map(|i| i % 10 != 0).collect::<BitBuffer>(),
            nulls_every_tenth(),
        )
        .into_array(),
        DecimalArray::new(
            (0..100)
                .map(|i| if i % 10 == 0 { 99i64 } else { 7 })
                .collect::<Buffer<_>>(),
            DecimalDType::new(10, 2),
            nulls_every_tenth(),
            &mut ctx,
        )
        .into_array(),
    ];
    for base in arrays {
        for sliced in [false, true] {
            let array = if sliced {
                base.slice(1..99)?
            } else {
                base.clone()
            };
            assert!(is_constant_for_compression(&array, true, &mut ctx)?);
            let compressed = empty_compressor().compress(&array, &mut ctx)?;
            assert!(compressed.is::<Masked>());
            assert!(compressed.children()[0].is::<Constant>());
            assert_arrays_eq!(compressed, array, &mut ctx);
        }
    }
    Ok(())
}
