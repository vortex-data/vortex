// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::MapDType;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ForeignExtDType;
use crate::dtype::field::Field;
use crate::dtype::field::FieldPath;
use crate::dtype::proto::dtype as pb;
use crate::dtype::proto::dtype::d_type::DtypeType;
use crate::dtype::proto::dtype::field::FieldType;
use crate::dtype::session::DTypeSessionExt;

impl DType {
    /// Constructs a DType from its protobuf representation.
    pub fn from_proto(value: &pb::DType, session: &VortexSession) -> VortexResult<Self> {
        match value
            .dtype_type
            .as_ref()
            .ok_or_else(|| vortex_err!("Unrecognized DType"))?
        {
            DtypeType::Null(_) => Ok(Self::Null),
            DtypeType::Bool(b) => Ok(Self::Bool(b.nullable.into())),
            DtypeType::Primitive(p) => {
                let ptype = pb::PType::try_from(p.r#type).map_err(|_| {
                    vortex_err!(
                        "protobuf Primitive type must be a known PType, got {}",
                        p.r#type
                    )
                })?;
                Ok(Self::Primitive(ptype.into(), p.nullable.into()))
            }
            DtypeType::Decimal(d) => Ok(Self::Decimal(
                DecimalDType::try_new(
                    d.precision
                        .try_into()
                        .map_err(|_| vortex_err!("proto precision could not be downcast to u8"))?,
                    d.scale
                        .try_into()
                        .map_err(|_| vortex_err!("proto scale could not be downcast to i8"))?,
                )?,
                d.nullable.into(),
            )),
            DtypeType::Utf8(u) => Ok(Self::Utf8(u.nullable.into())),
            DtypeType::Binary(b) => Ok(Self::Binary(b.nullable.into())),
            DtypeType::FixedSizeBinary(b) => Ok(Self::FixedSizeBinary(b.size, b.nullable.into())),
            DtypeType::List(l) => {
                let nullable = l.nullable.into();
                Ok(Self::List(
                    DType::from_proto(
                        l.element_type
                            .as_ref()
                            .ok_or_else(|| vortex_err!("Invalid list element type"))?
                            .as_ref(),
                        session,
                    )
                    .map(Arc::new)?,
                    nullable,
                ))
            }
            DtypeType::FixedSizeList(fsl) => {
                let nullable = fsl.nullable.into();
                Ok(Self::FixedSizeList(
                    DType::from_proto(
                        fsl.element_type
                            .as_ref()
                            .ok_or_else(|| vortex_err!("Invalid fixed-size list element type"))?
                            .as_ref(),
                        session,
                    )
                    .map(Arc::new)?,
                    fsl.size,
                    nullable,
                ))
            }
            DtypeType::Map(map) => Ok(Self::Map(
                MapDType::try_new(
                    DType::from_proto(
                        map.key_type
                            .as_ref()
                            .ok_or_else(|| vortex_err!("Invalid map key type"))?
                            .as_ref(),
                        session,
                    )?,
                    DType::from_proto(
                        map.value_type
                            .as_ref()
                            .ok_or_else(|| vortex_err!("Invalid map value type"))?
                            .as_ref(),
                        session,
                    )?,
                    map.keys_sorted,
                )?,
                map.nullable.into(),
            )),
            DtypeType::Struct(s) => {
                if s.names.len() != s.dtypes.len() {
                    vortex_bail!(
                        "Struct field names and dtypes must have the same length, got {} names and {} dtypes",
                        s.names.len(),
                        s.dtypes.len()
                    );
                }

                Ok(Self::Struct(
                    StructFields::new(
                        s.names.iter().map(|s| s.as_str()).collect(),
                        s.dtypes
                            .iter()
                            .map(|dt| DType::from_proto(dt, session))
                            .collect::<VortexResult<Vec<_>>>()?,
                    ),
                    s.nullable.into(),
                ))
            }
            DtypeType::Union(u) => {
                let names = u.names.iter().map(|s| s.as_str()).collect();
                let dtypes = u
                    .dtypes
                    .iter()
                    .map(|dt| DType::from_proto(dt, session))
                    .collect::<VortexResult<Vec<_>>>()?;
                let type_ids = u
                    .type_ids
                    .iter()
                    .map(|t| {
                        u8::try_from(*t).map_err(|_| {
                            vortex_err!("Union type_id {t} somehow does not fit in u8")
                        })
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                let variants = UnionVariants::try_new(names, dtypes, type_ids)?;
                Ok(Self::Union(variants, u.nullable.into()))
            }
            DtypeType::Variant(v) => Ok(Self::Variant(v.nullable.into())),
            DtypeType::Extension(e) => {
                #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
                let id = ExtId::new(e.id.as_str());
                let storage_dtype = DType::from_proto(
                    e.storage_dtype
                        .as_ref()
                        .ok_or_else(|| vortex_err!("Extension DType missing storage proto"))?,
                    session,
                )?;
                let ext_dtype = if let Some(vtable) = session.dtypes().registry().get(&id) {
                    vtable.deserialize(e.metadata(), storage_dtype)?
                } else if session.allows_unknown() {
                    ForeignExtDType::from_parts(id, e.metadata().to_vec(), storage_dtype)?
                } else {
                    return Err(vortex_err!("Unregistered extension type ID: {}", e.id));
                };
                Ok(Self::Extension(ext_dtype))
            }
        }
    }
}

impl TryFrom<&DType> for pb::DType {
    type Error = VortexError;

    fn try_from(value: &DType) -> VortexResult<Self> {
        Ok(Self {
            dtype_type: Some(match value {
                DType::Null => DtypeType::Null(pb::Null {}),
                DType::Bool(null) => DtypeType::Bool(pb::Bool {
                    nullable: (*null).into(),
                }),
                DType::Primitive(ptype, null) => DtypeType::Primitive(pb::Primitive {
                    r#type: pb::PType::from(*ptype).into(),
                    nullable: (*null).into(),
                }),
                DType::Decimal(decimal, null) => DtypeType::Decimal(pb::Decimal {
                    precision: decimal.precision() as u32,
                    scale: decimal.scale() as i32,
                    nullable: (*null).into(),
                }),
                DType::Utf8(null) => DtypeType::Utf8(pb::Utf8 {
                    nullable: (*null).into(),
                }),
                DType::Binary(null) => DtypeType::Binary(pb::Binary {
                    nullable: (*null).into(),
                }),
                DType::FixedSizeBinary(size, null) => {
                    DtypeType::FixedSizeBinary(pb::FixedSizeBinary {
                        size: *size,
                        nullable: (*null).into(),
                    })
                }
                DType::List(edt, null) => DtypeType::List(Box::new(pb::List {
                    element_type: Some(Box::new(edt.as_ref().try_into()?)),
                    nullable: (*null).into(),
                })),
                DType::FixedSizeList(edt, size, null) => {
                    DtypeType::FixedSizeList(Box::new(pb::FixedSizeList {
                        element_type: Some(Box::new(edt.as_ref().try_into()?)),
                        size: *size,
                        nullable: (*null).into(),
                    }))
                }
                DType::Map(map, null) => {
                    let key_dtype = map.key_dtype();
                    let value_dtype = map.value_dtype();
                    DtypeType::Map(Box::new(pb::Map {
                        key_type: Some(Box::new(Self::try_from(&key_dtype)?)),
                        value_type: Some(Box::new(Self::try_from(&value_dtype)?)),
                        keys_sorted: map.keys_sorted(),
                        nullable: (*null).into(),
                    }))
                }
                DType::Struct(s, null) => DtypeType::Struct(pb::Struct {
                    names: s.names().iter().map(|s| s.as_ref().to_string()).collect(),
                    dtypes: s
                        .fields()
                        .map(|d| Self::try_from(&d))
                        .collect::<VortexResult<Vec<_>>>()?,
                    nullable: (*null).into(),
                }),
                DType::Union(uv, null) => DtypeType::Union(pb::Union {
                    names: uv.names().iter().map(|n| n.as_ref().to_string()).collect(),
                    dtypes: uv
                        .variants()
                        .map(|d| Self::try_from(&d))
                        .collect::<VortexResult<Vec<_>>>()?,
                    type_ids: uv.type_ids().iter().map(|t| *t as i32).collect(),
                    nullable: (*null).into(),
                }),
                DType::Variant(null) => DtypeType::Variant(pb::Variant {
                    nullable: (*null).into(),
                }),
                DType::Extension(e) => DtypeType::Extension(Box::new(pb::Extension {
                    id: e.id().as_ref().into(),
                    storage_dtype: Some(Box::new(e.storage_dtype().try_into()?)),
                    metadata: Some(e.serialize_metadata()?),
                })),
            }),
        })
    }
}

impl From<pb::PType> for PType {
    fn from(value: pb::PType) -> Self {
        use pb::PType::*;
        match value {
            U8 => Self::U8,
            U16 => Self::U16,
            U32 => Self::U32,
            U64 => Self::U64,
            I8 => Self::I8,
            I16 => Self::I16,
            I32 => Self::I32,
            I64 => Self::I64,
            F16 => Self::F16,
            F32 => Self::F32,
            F64 => Self::F64,
        }
    }
}

impl From<PType> for pb::PType {
    fn from(value: PType) -> Self {
        use pb::PType::*;
        match value {
            PType::U8 => U8,
            PType::U16 => U16,
            PType::U32 => U32,
            PType::U64 => U64,
            PType::I8 => I8,
            PType::I16 => I16,
            PType::I32 => I32,
            PType::I64 => I64,
            PType::F16 => F16,
            PType::F32 => F32,
            PType::F64 => F64,
        }
    }
}

impl TryFrom<&pb::FieldPath> for FieldPath {
    type Error = VortexError;

    fn try_from(value: &pb::FieldPath) -> Result<Self, Self::Error> {
        let mut path = Vec::with_capacity(value.path.len());
        for field in value.path.iter() {
            match field
                .field_type
                .as_ref()
                .ok_or_else(|| vortex_err!("FieldPath part missing type"))?
            {
                FieldType::Name(name) => path.push(Field::from(name.as_str())),
            }
        }
        Ok(FieldPath::from(path))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_session::VortexSession;

    use super::*;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Field;
    use crate::dtype::FieldPath;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::dtype::proto::dtype::d_type::DtypeType;
    use crate::dtype::proto::dtype::field::FieldType;
    use crate::dtype::test::SESSION;
    use crate::extension::tests::extension_dtype;

    fn round_trip_dtype(dtype: &DType) -> DType {
        round_trip_dtype_with_session(dtype, &SESSION)
    }

    fn round_trip_dtype_with_session(dtype: &DType, session: &VortexSession) -> DType {
        let pb_dtype = pb::DType::try_from(dtype).unwrap();
        DType::from_proto(&pb_dtype, session).expect("Failed to convert from protobuf")
    }

    #[test]
    fn test_primitive_types_round_trip() {
        let test_cases = vec![
            DType::Null,
            DType::Bool(Nullability::NonNullable),
            DType::Bool(Nullability::Nullable),
            DType::Primitive(PType::U8, Nullability::NonNullable),
            DType::Primitive(PType::I32, Nullability::Nullable),
            DType::Primitive(PType::F64, Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            DType::Binary(Nullability::NonNullable),
            DType::FixedSizeBinary(16, Nullability::NonNullable),
            DType::FixedSizeBinary(4, Nullability::Nullable),
        ];

        for dtype in test_cases {
            let converted = round_trip_dtype(&dtype);
            assert_eq!(dtype, converted, "Failed for dtype: {:?}", dtype);
        }
    }

    #[test]
    fn test_decimal_round_trip() {
        let decimal_types = vec![
            DType::Decimal(DecimalDType::new(10, 2), Nullability::NonNullable),
            DType::Decimal(DecimalDType::new(38, -5), Nullability::Nullable),
            DType::Decimal(DecimalDType::new(76, 20), Nullability::NonNullable),
        ];

        for dtype in decimal_types {
            let converted = round_trip_dtype(&dtype);
            assert_eq!(dtype, converted);
        }
    }

    #[test]
    fn test_struct_round_trip() {
        let struct_dtype = DType::Struct(
            StructFields::from_iter([
                ("id", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("name", DType::Utf8(Nullability::Nullable)),
                ("active", DType::Bool(Nullability::NonNullable)),
            ]),
            Nullability::NonNullable,
        );

        let converted = round_trip_dtype(&struct_dtype);
        assert_eq!(struct_dtype, converted);
    }

    #[test]
    fn test_nested_struct_round_trip() {
        let inner_struct = DType::Struct(
            StructFields::from_iter([
                ("street", DType::Utf8(Nullability::NonNullable)),
                ("city", DType::Utf8(Nullability::NonNullable)),
            ]),
            Nullability::Nullable,
        );

        let outer_struct = DType::Struct(
            StructFields::from_iter([
                ("name", DType::Utf8(Nullability::NonNullable)),
                ("address", inner_struct),
            ]),
            Nullability::NonNullable,
        );

        let converted = round_trip_dtype(&outer_struct);
        assert_eq!(outer_struct, converted);
    }

    #[test]
    fn test_list_round_trip() {
        let list_types = vec![
            // List types
            DType::List(
                Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
                Nullability::Nullable,
            ),
            DType::List(
                Arc::new(DType::Utf8(Nullability::Nullable)),
                Nullability::NonNullable,
            ),
            DType::List(
                Arc::new(DType::List(
                    Arc::new(DType::Bool(Nullability::NonNullable)),
                    Nullability::Nullable,
                )),
                Nullability::NonNullable,
            ),
            // FixedSizeList types
            DType::FixedSizeList(
                Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
                3,
                Nullability::Nullable,
            ),
            DType::FixedSizeList(
                Arc::new(DType::Utf8(Nullability::Nullable)),
                5,
                Nullability::NonNullable,
            ),
            DType::FixedSizeList(
                Arc::new(DType::FixedSizeList(
                    Arc::new(DType::Primitive(PType::F64, Nullability::NonNullable)),
                    2,
                    Nullability::Nullable,
                )),
                4,
                Nullability::NonNullable,
            ),
        ];

        for dtype in list_types {
            let converted = round_trip_dtype(&dtype);
            assert_eq!(dtype, converted);
        }
    }

    #[test]
    fn test_nested_map_round_trip() {
        let inner_map = DType::map(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            true,
            Nullability::NonNullable,
        )
        .unwrap();
        let map = DType::map(
            inner_map,
            DType::Utf8(Nullability::Nullable),
            false,
            Nullability::Nullable,
        )
        .unwrap();
        let dtype = DType::struct_([("map", map)], Nullability::NonNullable);

        assert_eq!(round_trip_dtype(&dtype), dtype);
    }

    #[test]
    fn test_extension_round_trip() -> VortexResult<()> {
        let ext_dtype = DType::Extension(extension_dtype(
            vec![0],
            DType::Primitive(PType::I64, Nullability::Nullable),
        )?);
        let session = VortexSession::empty();
        session.allow_unknown();
        let converted = round_trip_dtype_with_session(&ext_dtype, &session);
        assert_eq!(ext_dtype, converted);
        Ok(())
    }

    #[test]
    fn test_variant_round_trip() {
        let converted = round_trip_dtype(&DType::Variant(Nullability::Nullable));
        assert_eq!(DType::Variant(Nullability::Nullable), converted);
    }

    #[test]
    fn test_union_round_trip_proto() {
        let variants = UnionVariants::new(
            ["int", "str"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
        )
        .unwrap();
        let dtype = DType::Union(variants, Nullability::NonNullable);
        let converted = round_trip_dtype(&dtype);
        assert_eq!(dtype, converted);
    }

    #[test]
    fn test_union_round_trip_proto_with_inner_and_outer_nullability() {
        let variants = UnionVariants::new(
            ["null_variant", "str"].into(),
            vec![DType::Null, DType::Utf8(Nullability::NonNullable)],
        )
        .unwrap();

        let dtype = DType::Union(variants, Nullability::Nullable);
        let converted = round_trip_dtype(&dtype);
        assert_eq!(dtype, converted);
    }

    #[test]
    fn test_union_round_trip_proto_with_type_id_indirection() {
        let variants = UnionVariants::try_new(
            ["a", "b", "c"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
                DType::Bool(Nullability::NonNullable),
            ],
            vec![0, 5, 7],
        )
        .unwrap();

        let dtype = DType::Union(variants, Nullability::Nullable);
        let converted = round_trip_dtype(&dtype);
        assert_eq!(dtype, converted);

        let DType::Union(uv, _) = &converted else {
            panic!("Expected Union");
        };
        assert_eq!(uv.type_ids(), &[0, 5, 7]);
        assert!(!uv.is_consecutive());
    }

    #[test]
    fn test_union_proto_rejects_out_of_range_type_id() {
        let proto = pb::DType {
            dtype_type: Some(DtypeType::Union(pb::Union {
                names: vec!["a".to_string()],
                dtypes: vec![
                    pb::DType::try_from(&DType::Primitive(PType::I32, Nullability::NonNullable))
                        .unwrap(),
                ],
                // 256 does not fit in u8.
                type_ids: vec![256],
                nullable: false,
            })),
        };

        let result = DType::from_proto(&proto, &SESSION);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("does not fit in u8")
        );
    }

    #[test]
    fn test_nested_union_round_trip_proto() {
        let inner_union = DType::Union(
            UnionVariants::new(
                ["a", "b"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Utf8(Nullability::NonNullable),
                ],
            )
            .unwrap(),
            Nullability::NonNullable,
        );

        let struct_with_union = DType::Struct(
            StructFields::from_iter([
                ("id", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("inner", inner_union),
            ]),
            Nullability::NonNullable,
        );

        let outer_union = DType::Union(
            UnionVariants::new(
                ["plain", "nested"].into(),
                vec![DType::Utf8(Nullability::NonNullable), struct_with_union],
            )
            .unwrap(),
            Nullability::Nullable,
        );

        let converted = round_trip_dtype(&outer_union);
        assert_eq!(outer_union, converted);
    }

    #[test]
    fn test_field_path_round_trip() {
        let test_paths = vec![
            FieldPath::root(),
            FieldPath::from(vec![Field::from("field1")]),
            FieldPath::from(vec![
                Field::from("field1"),
                Field::from("field2"),
                Field::from("field3"),
            ]),
        ];

        for path in test_paths {
            let pb_path = pb::FieldPath {
                path: path
                    .parts()
                    .iter()
                    .map(|f| pb::Field {
                        field_type: Some(FieldType::Name(f.as_name().unwrap().to_string())),
                    })
                    .collect(),
            };

            let converted = FieldPath::try_from(&pb_path).expect("Failed to convert FieldPath");
            assert_eq!(path, converted);
        }
    }

    #[test]
    fn test_ptype_conversions() {
        let ptypes = vec![
            PType::U8,
            PType::U16,
            PType::U32,
            PType::U64,
            PType::I8,
            PType::I16,
            PType::I32,
            PType::I64,
            PType::F16,
            PType::F32,
            PType::F64,
        ];

        for ptype in ptypes {
            let pb_ptype = pb::PType::from(ptype);
            let converted = PType::from(pb_ptype);
            assert_eq!(ptype, converted);
        }
    }

    #[rstest]
    #[case::first_unused(11)]
    #[case::negative(-1)]
    #[case::max(i32::MAX)]
    fn test_from_proto_rejects_unknown_ptype(#[case] raw: i32) {
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::Primitive(pb::Primitive {
                r#type: raw,
                nullable: false,
            })),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        let expected = format!("protobuf Primitive type must be a known PType, got {raw}");
        assert!(result.is_err_and(|err| err.to_string().contains(&expected)));
    }

    #[test]
    fn test_from_proto_rejects_unknown_ptype_in_struct_field() {
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::Struct(pb::Struct {
                names: vec!["typed_value".to_string()],
                dtypes: vec![pb::DType {
                    dtype_type: Some(DtypeType::Primitive(pb::Primitive {
                        r#type: 11,
                        nullable: true,
                    })),
                }],
                nullable: false,
            })),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err_and(|err| {
            err.to_string()
                .contains("protobuf Primitive type must be a known PType, got 11")
        }));
    }

    #[test]
    fn test_from_proto_rejects_mismatched_struct_arity() {
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::Struct(pb::Struct {
                names: vec!["field".to_string()],
                dtypes: Vec::new(),
                nullable: false,
            })),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err_and(|err| {
            err.to_string()
                .contains("Struct field names and dtypes must have the same length")
        }));
    }

    #[test]
    fn test_invalid_decimal_from_proto() {
        // Test precision that doesn't fit in u8
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::Decimal(pb::Decimal {
                precision: 300, // Too large for u8
                scale: 2,
                nullable: false,
            })),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err());
    }

    #[test]
    fn test_missing_dtype_type() {
        let pb_dtype = pb::DType { dtype_type: None };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Unrecognized DType")
        );
    }

    #[test]
    fn test_missing_list_element() {
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::List(Box::new(pb::List {
                element_type: None,
                nullable: false,
            }))),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid list element type")
        );
    }

    #[test]
    fn test_missing_extension_storage() {
        // Storage presence is validated before looking up the extension ID in the registry.
        let pb_dtype = pb::DType {
            dtype_type: Some(DtypeType::Extension(Box::new(pb::Extension {
                id: "test.generic".to_string(),
                storage_dtype: None,
                metadata: None,
            }))),
        };

        let result = DType::from_proto(&pb_dtype, &SESSION);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Extension DType missing storage proto")
        );
    }

    #[test]
    fn test_unknown_extension_allow_unknown() {
        let session = VortexSession::empty();
        session.allow_unknown();
        let proto = pb::DType {
            dtype_type: Some(DtypeType::Extension(Box::new(pb::Extension {
                id: "vortex.test.foreign_ext".to_string(),
                storage_dtype: Some(Box::new(pb::DType {
                    dtype_type: Some(DtypeType::Primitive(pb::Primitive {
                        r#type: pb::PType::I32.into(),
                        nullable: false,
                    })),
                })),
                metadata: Some(vec![1, 2, 3]),
            }))),
        };

        let dtype = DType::from_proto(&proto, &session).unwrap();
        let DType::Extension(ext) = &dtype else {
            panic!("Expected extension dtype");
        };
        assert_eq!(ext.id().as_ref(), "vortex.test.foreign_ext");
        assert_eq!(ext.serialize_metadata().unwrap(), vec![1, 2, 3]);
        assert_eq!(
            ext.storage_dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );

        let roundtrip = pb::DType::try_from(&dtype).unwrap();
        let DtypeType::Extension(roundtrip_ext) = roundtrip.dtype_type.unwrap() else {
            panic!("Expected extension dtype");
        };
        assert_eq!(roundtrip_ext.id, "vortex.test.foreign_ext");
        assert_eq!(roundtrip_ext.metadata(), &[1, 2, 3]);
    }
}
