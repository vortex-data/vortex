// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Serde serialization and deserialization for DTypes

pub(crate) mod flatbuffers;

mod proto;

#[expect(clippy::module_inception)]
#[cfg(feature = "serde")]
mod serde;

#[cfg(feature = "serde")]
pub use serde::*;

#[cfg(test)]
mod coherence_tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    #[cfg(feature = "serde")]
    use serde::de::DeserializeSeed;
    use vortex_error::VortexExpect;

    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::generate::draw_dtype;
    use crate::dtype::proto::dtype as pb;
    #[cfg(feature = "serde")]
    use crate::dtype::serde::DTypeSerde;
    use crate::dtype::test::SESSION;
    use crate::extension::datetime::Date;
    use crate::extension::datetime::Duration;
    use crate::extension::datetime::Time;
    use crate::extension::datetime::TimeUnit;
    use crate::extension::datetime::Timestamp;
    use crate::flatbuffers::FlatBuffer;
    use crate::flatbuffers::WriteFlatBufferExt;

    fn draw_extended_dtype(tc: &TestCase) -> DType {
        const UNITS: [TimeUnit; 4] = [
            TimeUnit::Nanoseconds,
            TimeUnit::Microseconds,
            TimeUnit::Milliseconds,
            TimeUnit::Seconds,
        ];
        let nullability = Nullability::from(tc.draw(gs::booleans()));
        match tc.draw(gs::integers::<u8>().max_value(7)) {
            0 => {
                let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
                DType::Extension(Duration::new(unit, nullability).erased())
            }
            1 => {
                let unit = if tc.draw(gs::booleans()) {
                    TimeUnit::Days
                } else {
                    TimeUnit::Milliseconds
                };
                DType::Extension(Date::new(unit, nullability).erased())
            }
            2 => {
                let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
                let tz = tc.draw(gs::booleans()).then(|| "UTC".into());
                DType::Extension(Timestamp::new_with_tz(unit, tz, nullability).erased())
            }
            3 => {
                let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
                DType::Extension(Time::new(unit, nullability).erased())
            }
            _ => draw_dtype(tc, 2),
        }
    }

    fn assert_roundtrip_coherence(dtype: &DType) {
        let fb_bytes = dtype
            .write_flatbuffer_bytes()
            .vortex_expect("serialize DType to FlatBuffers");
        let from_fb = DType::from_flatbuffer(FlatBuffer::from(fb_bytes), &SESSION)
            .vortex_expect("deserialize DType from FlatBuffers");

        let pb_dtype = pb::DType::try_from(dtype).vortex_expect("serialize DType to Proto");
        let from_pb =
            DType::from_proto(&pb_dtype, &SESSION).vortex_expect("deserialize DType from Proto");

        assert_eq!(&from_fb, dtype);
        assert_eq!(&from_pb, dtype);

        #[cfg(feature = "serde")]
        {
            let json = serde_json::to_string(dtype).expect("serialize DType to JSON");
            let mut deserializer = serde_json::Deserializer::from_str(&json);
            let from_json = DTypeSerde::<DType>::new(&SESSION)
                .deserialize(&mut deserializer)
                .expect("deserialize DType from JSON");
            assert_eq!(&from_json, dtype);
        }
    }

    /// Every generated DType must roundtrip identically across FlatBuffers, Proto, and JSON.
    #[hegel::test(test_cases = 200)]
    fn dtype_serde_roundtrip_coherence(tc: TestCase) {
        let dtype = draw_extended_dtype(&tc);
        assert_roundtrip_coherence(&dtype);
    }

    #[test]
    fn test_dtype_serde_roundtrip_corner_cases() {
        assert_roundtrip_coherence(&DType::FixedSizeBinary(0, Nullability::Nullable));

        let inner_map = DType::map(
            DType::Utf8(Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            true,
            Nullability::NonNullable,
        )
        .vortex_expect("non-nullable map key");
        let nested_map = DType::map(
            inner_map,
            DType::Utf8(Nullability::Nullable),
            false,
            Nullability::Nullable,
        )
        .vortex_expect("non-nullable map key");
        assert_roundtrip_coherence(&nested_map);
    }
}

#[cfg(test)]
#[cfg(feature = "serde")]
mod tests {
    use rstest::rstest;
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serialize;
    use serde::Serializer;
    use serde::de::DeserializeSeed;
    use serde::de::IntoDeserializer;
    use serde_test::Token;
    use serde_test::assert_de_tokens;
    use serde_test::assert_tokens;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtDTypeRef;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::dtype::serde::DTypeSerde;
    use crate::dtype::test::SESSION;
    use crate::extension::datetime::Duration;
    use crate::extension::datetime::TimeUnit;

    #[derive(Debug, PartialEq)]
    struct SessionDType(DType);

    impl Serialize for SessionDType {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.0.serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for SessionDType {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            DTypeSerde::<DType>::new(&SESSION)
                .deserialize(deserializer)
                .map(Self)
        }
    }

    fn roundtrip_json(dtype: &DType, session: &VortexSession) -> DType {
        let json = serde_json::to_string(dtype).expect("serialize DType to JSON");
        let mut deserializer = serde_json::Deserializer::from_str(&json);
        DTypeSerde::<DType>::new(session)
            .deserialize(&mut deserializer)
            .expect("deserialize DType from JSON")
    }

    #[test]
    fn test_serde_decimal_roundtrip() {
        assert_tokens(
            &DecimalDType::new(76, -128),
            &[
                Token::Struct {
                    name: "DecimalDType",
                    len: 2,
                },
                Token::Str("precision"),
                Token::U8(76),
                Token::Str("scale"),
                Token::I8(-128),
                Token::StructEnd,
            ],
        );
    }

    #[rstest]
    #[case::zero_precision(0, 0, "decimal precision must be between 1 and 76")]
    #[case::excessive_precision(77, 0, "decimal precision 77 exceeds MAX_PRECISION 76")]
    #[case::scale_above_precision(2, 3, "decimal scale 3 is greater than precision 2")]
    fn test_serde_decimal_rejects_invalid_dtype(
        #[case] precision: u8,
        #[case] scale: i8,
        #[case] message: &str,
    ) {
        let value = serde_json::json!({ "precision": precision, "scale": scale });
        let error = serde_json::from_value::<DecimalDType>(value).unwrap_err();

        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_serde_ptype_json() {
        // Ensure we serialize PTypes to lowercase.
        let serialized = serde_json::to_string(&PType::U8).unwrap();
        assert_eq!(serialized, "\"u8\"");
        assert_eq!(serde_json::from_str::<PType>("\"u8\"").unwrap(), PType::U8);
    }

    #[test]
    fn test_serde_ptype() {
        assert_tokens(
            &PType::U8,
            &[Token::UnitVariant {
                name: "PType",
                variant: "u8",
            }],
        );
    }

    #[test]
    fn test_serde_dtype_tokens_roundtrip() {
        assert_tokens(
            &SessionDType(DType::from(PType::U8)),
            &[
                Token::TupleVariant {
                    name: "DType",
                    variant: "Primitive",
                    len: 2,
                },
                Token::UnitVariant {
                    name: "PType",
                    variant: "u8",
                },
                Token::Bool(false),
                Token::TupleVariantEnd,
            ],
        );

        assert_tokens(
            &SessionDType(DType::Variant(Nullability::NonNullable)),
            &[
                Token::NewtypeVariant {
                    name: "DType",
                    variant: "Variant",
                },
                Token::Bool(false),
            ],
        );

        // Verify variant indices match `Serialize` order: Extension = 9, Variant = 10, Union = 11.
        let ext =
            DType::Extension(Duration::new(TimeUnit::Seconds, Nullability::Nullable).erased());
        assert_tokens(
            &SessionDType(ext.clone()),
            &[
                Token::NewtypeVariant {
                    name: "DType",
                    variant: "Extension",
                },
                Token::Struct {
                    name: "ExtDType",
                    len: 3,
                },
                Token::Str("id"),
                Token::Str("vortex.duration"),
                Token::Str("storage_dtype"),
                Token::TupleVariant {
                    name: "DType",
                    variant: "Primitive",
                    len: 2,
                },
                Token::UnitVariant {
                    name: "PType",
                    variant: "i64",
                },
                Token::Bool(true),
                Token::TupleVariantEnd,
                Token::Str("metadata"),
                Token::Seq { len: Some(1) },
                Token::U8(u8::from(TimeUnit::Seconds)),
                Token::SeqEnd,
                Token::StructEnd,
            ],
        );
        // Deserialize Extension (9), Variant (10), and Union (11) by numeric variant index.
        assert_de_tokens(
            &SessionDType(ext),
            &[
                Token::Enum { name: "DType" },
                Token::U64(9),
                Token::Struct {
                    name: "ExtDType",
                    len: 3,
                },
                Token::Str("id"),
                Token::Str("vortex.duration"),
                Token::Str("storage_dtype"),
                Token::TupleVariant {
                    name: "DType",
                    variant: "Primitive",
                    len: 2,
                },
                Token::UnitVariant {
                    name: "PType",
                    variant: "i64",
                },
                Token::Bool(true),
                Token::TupleVariantEnd,
                Token::Str("metadata"),
                Token::Seq { len: Some(1) },
                Token::U8(u8::from(TimeUnit::Seconds)),
                Token::SeqEnd,
                Token::StructEnd,
            ],
        );

        assert_de_tokens(
            &SessionDType(DType::Variant(Nullability::Nullable)),
            &[
                Token::Enum { name: "DType" },
                Token::U64(10),
                Token::Bool(true),
            ],
        );

        assert_tokens(
            &SessionDType(DType::FixedSizeBinary(16, Nullability::Nullable)),
            &[
                Token::TupleVariant {
                    name: "DType",
                    variant: "FixedSizeBinary",
                    len: 2,
                },
                Token::U32(16),
                Token::Bool(true),
                Token::TupleVariantEnd,
            ],
        );

        let map_dtype = DType::map(
            DType::Utf8(Nullability::NonNullable),
            DType::Primitive(PType::I32, Nullability::Nullable),
            true,
            Nullability::Nullable,
        )
        .unwrap();
        assert_tokens(
            &SessionDType(map_dtype),
            &[
                Token::TupleVariant {
                    name: "DType",
                    variant: "Map",
                    len: 4,
                },
                Token::NewtypeVariant {
                    name: "DType",
                    variant: "Utf8",
                },
                Token::Bool(false),
                Token::TupleVariant {
                    name: "DType",
                    variant: "Primitive",
                    len: 2,
                },
                Token::UnitVariant {
                    name: "PType",
                    variant: "i32",
                },
                Token::Bool(true),
                Token::TupleVariantEnd,
                Token::Bool(true),
                Token::Bool(true),
                Token::TupleVariantEnd,
            ],
        );

        let union_dtype = DType::Union(
            UnionVariants::new(["value"].into(), vec![DType::Utf8(Nullability::Nullable)]).unwrap(),
            Nullability::Nullable,
        );
        assert_de_tokens(
            &SessionDType(union_dtype),
            &[
                Token::Enum { name: "DType" },
                Token::U64(11),
                Token::Tuple { len: 2 },
                Token::Struct {
                    name: "UnionVariants",
                    len: 3,
                },
                Token::Str("names"),
                Token::NewtypeStruct { name: "FieldNames" },
                Token::Seq { len: Some(1) },
                Token::Str("value"),
                Token::SeqEnd,
                Token::Str("dtypes"),
                Token::Seq { len: Some(1) },
                Token::NewtypeVariant {
                    name: "DType",
                    variant: "Utf8",
                },
                Token::Bool(true),
                Token::SeqEnd,
                Token::Str("type_ids"),
                Token::Seq { len: Some(1) },
                Token::U8(0),
                Token::SeqEnd,
                Token::StructEnd,
                Token::Bool(true),
                Token::TupleEnd,
            ],
        );
    }

    #[test]
    fn test_serde_union_dtype_json_roundtrip() {
        let dtype = DType::Union(
            UnionVariants::new(["value"].into(), vec![DType::Utf8(Nullability::Nullable)]).unwrap(),
            Nullability::Nullable,
        );

        let json = serde_json::to_string(&dtype).unwrap();
        assert_eq!(
            json,
            r#"{"Union":[{"names":["value"],"dtypes":[{"Utf8":true}],"type_ids":[0]},true]}"#
        );
        let mut deserializer = serde_json::Deserializer::from_str(&json);
        let deserialized: DType = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut deserializer)
            .unwrap();

        assert_eq!(deserialized, dtype);
        assert_eq!(deserialized.nullability(), Nullability::Nullable);
    }

    #[test]
    fn test_serde_ext_dtype_ref_roundtrip() -> VortexResult<()> {
        let registered: ExtDTypeRef =
            Duration::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
        let json = serde_json::to_string(&registered).map_err(std::io::Error::from)?;
        let mut de = serde_json::Deserializer::from_str(&json);
        let restored = DTypeSerde::<ExtDTypeRef>::new(&SESSION)
            .deserialize(&mut de)
            .map_err(std::io::Error::from)?;
        assert_eq!(restored, registered);

        #[expect(clippy::disallowed_methods, reason = "test-only extension id")]
        let foreign = ForeignExtDType::from_parts(
            ExtId::new("test.foreign"),
            vec![1, 2, 3],
            DType::Primitive(PType::I32, Nullability::NonNullable),
        )?;
        let foreign_dtype = DType::Extension(foreign.clone());

        let strict_json = serde_json::to_string(&foreign_dtype).map_err(std::io::Error::from)?;
        let mut strict_de = serde_json::Deserializer::from_str(&strict_json);
        assert!(
            DTypeSerde::<DType>::new(&SESSION)
                .deserialize(&mut strict_de)
                .is_err()
        );

        let permissive = VortexSession::empty();
        permissive.allow_unknown();
        assert_eq!(roundtrip_json(&foreign_dtype, &permissive), foreign_dtype);
        let foreign_json = serde_json::to_string(&foreign).map_err(std::io::Error::from)?;
        let mut foreign_de = serde_json::Deserializer::from_str(&foreign_json);
        assert_eq!(
            DTypeSerde::<ExtDTypeRef>::new(&permissive)
                .deserialize(&mut foreign_de)
                .map_err(std::io::Error::from)?,
            foreign
        );
        Ok(())
    }

    #[test]
    fn test_serde_nullability() {
        assert_tokens(&Nullability::NonNullable, &[Token::Bool(false)]);
    }

    #[test]
    fn test_serde_struct_dtype_json() {
        // Create a struct dtype with various field types
        let fields = StructFields::from_iter([
            ("name", DType::Utf8(Nullability::NonNullable)),
            ("age", DType::Primitive(PType::I32, Nullability::Nullable)),
            ("active", DType::Bool(Nullability::NonNullable)),
        ]);
        let struct_dtype = DType::Struct(fields, Nullability::Nullable);

        // Serialize to JSON
        let json = serde_json::to_string_pretty(&struct_dtype).unwrap();

        // Assert the JSON representation hasn't changed
        insta::assert_snapshot!(json, @r#"
        {
          "Struct": [
            {
              "names": [
                "name",
                "age",
                "active"
              ],
              "dtypes": [
                {
                  "Utf8": false
                },
                {
                  "Primitive": [
                    "i32",
                    true
                  ]
                },
                {
                  "Bool": false
                }
              ]
            },
            true
          ]
        }
        "#);

        // Deserialize back and verify round-trip
        let mut deserializer = serde_json::Deserializer::from_str(&json);
        let deserialized: DType = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut deserializer)
            .unwrap();
        assert_eq!(struct_dtype, deserialized);
    }

    #[test]
    fn test_serde_struct_fields_from_json_value() {
        let fields = StructFields::from_iter([
            ("name", DType::Utf8(Nullability::NonNullable)),
            ("age", DType::Primitive(PType::I32, Nullability::Nullable)),
        ]);

        let value: serde_json::Value = serde_json::to_value(&fields).unwrap();

        let json_str = value.to_string();
        let mut deserializer = serde_json::Deserializer::from_str(&json_str);
        let from_str: StructFields = DTypeSerde::<StructFields>::new(&SESSION)
            .deserialize(&mut deserializer)
            .unwrap();
        assert_eq!(fields, from_str);

        let deserializer = value.into_deserializer();
        let from_value: StructFields = DTypeSerde::<StructFields>::new(&SESSION)
            .deserialize(deserializer)
            .unwrap();
        assert_eq!(fields, from_value);
    }

    #[test]
    fn test_serde_positional_records() {
        let mut de =
            serde_json::Deserializer::from_str(r#"{"Struct":[[["name"],[{"Utf8":false}]],true]}"#);
        let decoded = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut de)
            .unwrap();
        assert_eq!(
            decoded,
            DType::struct_(
                [("name", DType::Utf8(Nullability::NonNullable))],
                Nullability::Nullable,
            )
        );

        let mut de = serde_json::Deserializer::from_str(
            r#"{"Union":[[["value"],[{"Utf8":true}],[0]],true]}"#,
        );
        let decoded = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut de)
            .unwrap();
        assert_eq!(
            decoded,
            DType::Union(
                UnionVariants::new(["value"].into(), vec![DType::Utf8(Nullability::Nullable)])
                    .unwrap(),
                Nullability::Nullable,
            )
        );

        let ext_json = format!(
            r#"{{"Extension":["vortex.duration",{{"Primitive":["i64",true]}},[{}]]}}"#,
            u8::from(TimeUnit::Seconds),
        );
        let mut de = serde_json::Deserializer::from_str(&ext_json);
        let decoded = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut de)
            .unwrap();
        assert_eq!(
            decoded,
            DType::Extension(Duration::new(TimeUnit::Seconds, Nullability::Nullable).erased())
        );
    }

    #[rstest]
    #[case::positional(r#"{"Struct":[[["name"],[]],false]}"#)]
    #[case::map(r#"{"Struct":[{"names":["name"],"dtypes":[]},false]}"#)]
    fn test_serde_struct_fields_rejects_mismatched_lengths(#[case] json: &str) {
        let mut de = serde_json::Deserializer::from_str(json);
        let err = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut de)
            .unwrap_err();
        assert!(err.to_string().contains("does not match"), "{err}");
    }
}
