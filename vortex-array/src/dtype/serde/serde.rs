// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::fmt;
use std::fmt::Formatter;
use std::marker::PhantomData;
use std::sync::Arc;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::de;
use serde::de::DeserializeSeed;
use serde::de::EnumAccess;
use serde::de::MapAccess;
use serde::de::SeqAccess;
use serde::de::VariantAccess;
use serde::de::Visitor;
use serde::ser::SerializeStruct;
use serde::ser::SerializeTupleVariant;
use vortex_session::VortexSession;

use crate::dtype::DType;
use crate::dtype::FieldNames;
use crate::dtype::Nullability;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::decimal::DecimalDType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ForeignExtDType;
use crate::dtype::session::DTypeSessionExt;

impl<'de> Deserialize<'de> for DecimalDType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "DecimalDType")]
        struct Fields {
            precision: u8,
            scale: i8,
        }

        let fields = Fields::deserialize(deserializer)?;
        Self::try_new(fields.precision, fields.scale).map_err(de::Error::custom)
    }
}

/// Serialize Nullability as a boolean
impl Serialize for Nullability {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        bool::from(*self).serialize(serializer)
    }
}

/// Deserialize Nullability from a boolean
impl<'de> Deserialize<'de> for Nullability {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        bool::deserialize(deserializer).map(Self::from)
    }
}

/// Seed for deserializing DType references that require session context.
pub struct DTypeSerde<'a, T> {
    session: &'a VortexSession,
    _marker: PhantomData<T>,
}

impl<'a, T> DTypeSerde<'a, T> {
    /// Create a new DTypeSerde seed.
    pub fn new(session: &'a VortexSession) -> Self {
        Self {
            session,
            _marker: PhantomData,
        }
    }
}

// ============================================================================
// DType Serialization (tuple variants to match derive format)
// ============================================================================

impl Serialize for DType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            DType::Null => serializer.serialize_unit_variant("DType", 0, "Null"),
            DType::Bool(n) => serializer.serialize_newtype_variant("DType", 1, "Bool", n),
            DType::Primitive(ptype, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 2, "Primitive", 2)?;
                state.serialize_field(ptype)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Decimal(decimal, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 3, "Decimal", 2)?;
                state.serialize_field(decimal)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Utf8(n) => serializer.serialize_newtype_variant("DType", 4, "Utf8", n),
            DType::Binary(n) => serializer.serialize_newtype_variant("DType", 5, "Binary", n),
            DType::FixedSizeBinary(size, n) => {
                let mut state =
                    serializer.serialize_tuple_variant("DType", 13, "FixedSizeBinary", 2)?;
                state.serialize_field(size)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::List(element_dtype, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 6, "List", 2)?;
                state.serialize_field(element_dtype.as_ref())?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::FixedSizeList(element_dtype, size, n) => {
                let mut state =
                    serializer.serialize_tuple_variant("DType", 7, "FixedSizeList", 3)?;
                state.serialize_field(element_dtype.as_ref())?;
                state.serialize_field(size)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Map(map, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 12, "Map", 4)?;
                state.serialize_field(&map.key_dtype())?;
                state.serialize_field(&map.value_dtype())?;
                state.serialize_field(&map.keys_sorted())?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Struct(fields, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 8, "Struct", 2)?;
                state.serialize_field(&fields)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Union(uv, n) => {
                let mut state = serializer.serialize_tuple_variant("DType", 11, "Union", 2)?;
                state.serialize_field(uv)?;
                state.serialize_field(n)?;
                state.end()
            }
            DType::Variant(n) => serializer.serialize_newtype_variant("DType", 10, "Variant", n),
            DType::Extension(ext) => {
                serializer.serialize_newtype_variant("DType", 9, "Extension", ext)
            }
        }
    }
}

impl Serialize for StructFields {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("StructFields", 2)?;
        state.serialize_field("names", self.names())?;
        let dtypes: Vec<DType> = self.fields().collect();
        state.serialize_field("dtypes", &dtypes)?;
        state.end()
    }
}

impl Serialize for UnionVariants {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("UnionVariants", 3)?;
        state.serialize_field("names", self.names())?;
        let dtypes: Vec<DType> = self.variants().collect();
        state.serialize_field("dtypes", &dtypes)?;
        state.serialize_field("type_ids", self.type_ids())?;
        state.end()
    }
}

// ============================================================================
// DType Deserialization with session context (DeserializeSeed)
// ============================================================================

impl<'de> DeserializeSeed<'de> for DTypeSerde<'_, DType> {
    type Value = DType;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        const VARIANTS: &[&str] = &[
            "Null",
            "Bool",
            "Primitive",
            "Decimal",
            "Utf8",
            "Binary",
            "List",
            "FixedSizeList",
            "Struct",
            "Extension",
            "Variant",
            "Union",
            "Map",
            "FixedSizeBinary",
        ];

        #[derive(Deserialize)]
        #[serde(variant_identifier)]
        enum DTypeVariant {
            Null,
            Bool,
            Primitive,
            Decimal,
            Utf8,
            Binary,
            List,
            FixedSizeList,
            Struct,
            Extension,
            Variant,
            Union,
            Map,
            FixedSizeBinary,
        }

        struct DTypeVisitor<'a> {
            session: &'a VortexSession,
        }

        impl<'de> Visitor<'de> for DTypeVisitor<'_> {
            type Value = DType;

            fn expecting(&self, f: &mut Formatter) -> fmt::Result {
                f.write_str("enum DType")
            }

            fn visit_enum<A>(self, data: A) -> Result<Self::Value, A::Error>
            where
                A: EnumAccess<'de>,
            {
                let (variant, access) = data.variant::<DTypeVariant>()?;
                match variant {
                    DTypeVariant::Null => {
                        access.unit_variant()?;
                        Ok(DType::Null)
                    }
                    DTypeVariant::Bool => {
                        let n = access.newtype_variant()?;
                        Ok(DType::Bool(n))
                    }
                    DTypeVariant::Primitive => access.tuple_variant(
                        2,
                        Tuple2Visitor::new(
                            DType::Primitive,
                            "Primitive tuple (ptype, nullability)",
                        ),
                    ),
                    DTypeVariant::Decimal => access.tuple_variant(
                        2,
                        Tuple2Visitor::new(DType::Decimal, "Decimal tuple (decimal, nullability)"),
                    ),
                    DTypeVariant::Utf8 => {
                        let n = access.newtype_variant()?;
                        Ok(DType::Utf8(n))
                    }
                    DTypeVariant::Binary => {
                        let n = access.newtype_variant()?;
                        Ok(DType::Binary(n))
                    }
                    DTypeVariant::FixedSizeBinary => access.tuple_variant(
                        2,
                        Tuple2Visitor::new(
                            DType::FixedSizeBinary,
                            "FixedSizeBinary tuple (size, nullability)",
                        ),
                    ),
                    DTypeVariant::List => access.tuple_variant(
                        2,
                        ListVisitor {
                            session: self.session,
                        },
                    ),
                    DTypeVariant::FixedSizeList => access.tuple_variant(
                        3,
                        FixedSizeListVisitor {
                            session: self.session,
                        },
                    ),
                    DTypeVariant::Map => access.tuple_variant(
                        4,
                        MapVisitor {
                            session: self.session,
                        },
                    ),
                    DTypeVariant::Struct => access.tuple_variant(
                        2,
                        StructVisitor {
                            session: self.session,
                        },
                    ),
                    DTypeVariant::Union => access.tuple_variant(
                        2,
                        UnionVisitor {
                            session: self.session,
                        },
                    ),
                    DTypeVariant::Variant => {
                        let n = access.newtype_variant()?;
                        Ok(DType::Variant(n))
                    }
                    DTypeVariant::Extension => {
                        let ext = access
                            .newtype_variant_seed(DTypeSerde::<ExtDTypeRef>::new(self.session))?;
                        Ok(DType::Extension(ext))
                    }
                }
            }
        }

        deserializer.deserialize_enum(
            "DType",
            VARIANTS,
            DTypeVisitor {
                session: self.session,
            },
        )
    }
}

struct Tuple2Visitor<A, B, F> {
    build: F,
    expected: &'static str,
    _marker: PhantomData<(A, B)>,
}

impl<A, B, F> Tuple2Visitor<A, B, F> {
    fn new(build: F, expected: &'static str) -> Self {
        Self {
            build,
            expected,
            _marker: PhantomData,
        }
    }
}

impl<'de, A, B, F> Visitor<'de> for Tuple2Visitor<A, B, F>
where
    A: Deserialize<'de>,
    B: Deserialize<'de>,
    F: FnOnce(A, B) -> DType,
{
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str(self.expected)
    }

    fn visit_seq<S>(self, mut seq: S) -> Result<Self::Value, S::Error>
    where
        S: SeqAccess<'de>,
    {
        let first = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let second = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        Ok((self.build)(first, second))
    }
}

struct MapVisitor<'a> {
    session: &'a VortexSession,
}

impl<'de> Visitor<'de> for MapVisitor<'_> {
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Map tuple (key_dtype, value_dtype, keys_sorted, nullability)")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let key = seq
            .next_element_seed(DTypeSerde::<DType>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let value = seq
            .next_element_seed(DTypeSerde::<DType>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        let keys_sorted = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(2, &self))?;
        let nullability = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(3, &self))?;

        DType::map(key, value, keys_sorted, nullability)
            .map_err(|error| de::Error::custom(error.to_string()))
    }
}

// ============================================================================
// Helper visitors for nested DType variants (with session)
// ============================================================================

struct ListVisitor<'a> {
    session: &'a VortexSession,
}

impl<'de> Visitor<'de> for ListVisitor<'_> {
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("List tuple (element_dtype, nullability)")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let element_dtype = seq
            .next_element_seed(DTypeSerde::<DType>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let nullability = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        Ok(DType::List(Arc::new(element_dtype), nullability))
    }
}

struct FixedSizeListVisitor<'a> {
    session: &'a VortexSession,
}

impl<'de> Visitor<'de> for FixedSizeListVisitor<'_> {
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("FixedSizeList tuple (element_dtype, size, nullability)")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let element_dtype = seq
            .next_element_seed(DTypeSerde::<DType>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let size = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        let nullability = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(2, &self))?;
        Ok(DType::FixedSizeList(
            Arc::new(element_dtype),
            size,
            nullability,
        ))
    }
}

struct StructVisitor<'a> {
    session: &'a VortexSession,
}

impl<'de> Visitor<'de> for StructVisitor<'_> {
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Struct tuple (fields, nullability)")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let fields = seq
            .next_element_seed(DTypeSerde::<StructFields>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let nullability = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        Ok(DType::Struct(fields, nullability))
    }
}

struct UnionVisitor<'a> {
    session: &'a VortexSession,
}

impl<'de> Visitor<'de> for UnionVisitor<'_> {
    type Value = DType;

    fn expecting(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Union tuple (variants, nullability)")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let variants = seq
            .next_element_seed(DTypeSerde::<UnionVariants>::new(self.session))?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let nullability = seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(1, &self))?;
        Ok(DType::Union(variants, nullability))
    }
}

impl<'de> DeserializeSeed<'de> for DTypeSerde<'_, UnionVariants> {
    type Value = UnionVariants;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        const FIELDS: &[&str] = &["names", "dtypes", "type_ids"];

        struct UnionVariantsInnerVisitor<'a> {
            session: &'a VortexSession,
        }

        impl<'de> Visitor<'de> for UnionVariantsInnerVisitor<'_> {
            type Value = UnionVariants;

            fn expecting(&self, f: &mut Formatter) -> fmt::Result {
                f.write_str("struct UnionVariants")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let names: FieldNames = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let dtypes = seq
                    .next_element_seed(DTypeSerde::<Vec<DType>>::new(self.session))?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let type_ids: Vec<u8> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;

                UnionVariants::try_new(names, dtypes, type_ids)
                    .map_err(|e| de::Error::custom(e.to_string()))
            }

            fn visit_map<V>(self, mut map: V) -> Result<Self::Value, V::Error>
            where
                V: MapAccess<'de>,
            {
                let mut names: Option<FieldNames> = None;
                let mut dtypes: Option<Vec<DType>> = None;
                let mut type_ids: Option<Vec<u8>> = None;

                while let Some(key) = map.next_key::<Cow<'_, str>>()? {
                    match key.as_ref() {
                        "names" => {
                            if names.is_some() {
                                return Err(de::Error::duplicate_field("names"));
                            }
                            names = Some(map.next_value()?);
                        }
                        "dtypes" => {
                            if dtypes.is_some() {
                                return Err(de::Error::duplicate_field("dtypes"));
                            }
                            dtypes = Some(
                                map.next_value_seed(DTypeSerde::<Vec<DType>>::new(self.session))?,
                            );
                        }
                        "type_ids" => {
                            if type_ids.is_some() {
                                return Err(de::Error::duplicate_field("type_ids"));
                            }
                            type_ids = Some(map.next_value()?);
                        }
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let names = names.ok_or_else(|| de::Error::missing_field("names"))?;
                let dtypes = dtypes.ok_or_else(|| de::Error::missing_field("dtypes"))?;
                let type_ids = type_ids.ok_or_else(|| de::Error::missing_field("type_ids"))?;

                UnionVariants::try_new(names, dtypes, type_ids)
                    .map_err(|e| de::Error::custom(e.to_string()))
            }
        }

        deserializer.deserialize_struct(
            "UnionVariants",
            FIELDS,
            UnionVariantsInnerVisitor {
                session: self.session,
            },
        )
    }
}

impl<'de> DeserializeSeed<'de> for DTypeSerde<'_, StructFields> {
    type Value = StructFields;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        const FIELDS: &[&str] = &["names", "dtypes"];

        fn build_struct_fields<E: de::Error>(
            names: FieldNames,
            dtypes: Vec<DType>,
        ) -> Result<StructFields, E> {
            if names.len() != dtypes.len() {
                return Err(de::Error::custom(format!(
                    "StructFields names length ({}) does not match dtypes length ({})",
                    names.len(),
                    dtypes.len()
                )));
            }
            Ok(StructFields::new(names, dtypes))
        }

        struct StructFieldsInnerVisitor<'a> {
            session: &'a VortexSession,
        }

        impl<'de> Visitor<'de> for StructFieldsInnerVisitor<'_> {
            type Value = StructFields;

            fn expecting(&self, f: &mut Formatter) -> fmt::Result {
                f.write_str("struct StructFields")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let names: FieldNames = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let dtypes = seq
                    .next_element_seed(DTypeSerde::<Vec<DType>>::new(self.session))?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;

                build_struct_fields(names, dtypes)
            }

            fn visit_map<V>(self, mut map: V) -> Result<Self::Value, V::Error>
            where
                V: MapAccess<'de>,
            {
                let mut names: Option<FieldNames> = None;
                let mut dtypes: Option<Vec<DType>> = None;

                while let Some(key) = map.next_key::<Cow<'_, str>>()? {
                    match key.as_ref() {
                        "names" => {
                            if names.is_some() {
                                return Err(de::Error::duplicate_field("names"));
                            }
                            names = Some(map.next_value()?);
                        }
                        "dtypes" => {
                            if dtypes.is_some() {
                                return Err(de::Error::duplicate_field("dtypes"));
                            }
                            dtypes = Some(
                                map.next_value_seed(DTypeSerde::<Vec<DType>>::new(self.session))?,
                            );
                        }
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let names = names.ok_or_else(|| de::Error::missing_field("names"))?;
                let dtypes = dtypes.ok_or_else(|| de::Error::missing_field("dtypes"))?;

                build_struct_fields(names, dtypes)
            }
        }

        deserializer.deserialize_struct(
            "StructFields",
            FIELDS,
            StructFieldsInnerVisitor {
                session: self.session,
            },
        )
    }
}

impl<'de> DeserializeSeed<'de> for DTypeSerde<'_, Vec<DType>> {
    type Value = Vec<DType>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DTypeVecVisitor<'a> {
            session: &'a VortexSession,
        }

        impl<'de> Visitor<'de> for DTypeVecVisitor<'_> {
            type Value = Vec<DType>;

            fn expecting(&self, f: &mut Formatter) -> fmt::Result {
                f.write_str("a sequence of DTypes")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut dtypes = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(dtype) =
                    seq.next_element_seed(DTypeSerde::<DType>::new(self.session))?
                {
                    dtypes.push(dtype);
                }
                Ok(dtypes)
            }
        }

        deserializer.deserialize_seq(DTypeVecVisitor {
            session: self.session,
        })
    }
}

// ============================================================================
// ExtDTypeRef Serialization
// ============================================================================

impl Serialize for ExtDTypeRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("ExtDType", 3)?;
        state.serialize_field("id", self.id().as_ref())?;
        state.serialize_field("storage_dtype", self.storage_dtype())?;
        state.serialize_field(
            "metadata",
            &self
                .serialize_metadata()
                .map_err(|e| serde::ser::Error::custom(e.to_string()))?,
        )?;
        state.end()
    }
}

// ============================================================================
// ExtDTypeRef Deserialization (with session context)
// ============================================================================

impl<'de> DeserializeSeed<'de> for DTypeSerde<'_, ExtDTypeRef> {
    type Value = ExtDTypeRef;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        const FIELDS: &[&str] = &["id", "storage_dtype", "metadata"];

        struct ExtDTypeVisitor<'a> {
            session: &'a VortexSession,
        }

        impl<'de> Visitor<'de> for ExtDTypeVisitor<'_> {
            type Value = ExtDTypeRef;

            fn expecting(&self, f: &mut Formatter) -> fmt::Result {
                f.write_str("struct ExtDType")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<ExtDTypeRef, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let id: Arc<str> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let storage_dtype = seq
                    .next_element_seed(DTypeSerde::<DType>::new(self.session))?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let metadata: Vec<u8> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;

                deserialize_ext_dtype(self.session, &id, storage_dtype, metadata)
            }

            fn visit_map<V>(self, mut map: V) -> Result<ExtDTypeRef, V::Error>
            where
                V: MapAccess<'de>,
            {
                let mut id: Option<Arc<str>> = None;
                let mut storage_dtype: Option<DType> = None;
                let mut metadata: Option<Vec<u8>> = None;

                while let Some(key) = map.next_key::<Cow<'_, str>>()? {
                    match key.as_ref() {
                        "id" => {
                            if id.is_some() {
                                return Err(de::Error::duplicate_field("id"));
                            }
                            id = Some(map.next_value()?);
                        }
                        "storage_dtype" => {
                            if storage_dtype.is_some() {
                                return Err(de::Error::duplicate_field("storage_dtype"));
                            }
                            storage_dtype =
                                Some(map.next_value_seed(DTypeSerde::<DType>::new(self.session))?);
                        }
                        "metadata" => {
                            if metadata.is_some() {
                                return Err(de::Error::duplicate_field("metadata"));
                            }
                            metadata = Some(map.next_value()?);
                        }
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let id = id.ok_or_else(|| de::Error::missing_field("id"))?;
                let storage_dtype =
                    storage_dtype.ok_or_else(|| de::Error::missing_field("storage_dtype"))?;
                let metadata = metadata.ok_or_else(|| de::Error::missing_field("metadata"))?;

                deserialize_ext_dtype(self.session, &id, storage_dtype, metadata)
            }
        }

        fn deserialize_ext_dtype<E: de::Error>(
            session: &VortexSession,
            id: &str,
            storage_dtype: DType,
            metadata: Vec<u8>,
        ) -> Result<ExtDTypeRef, E> {
            #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
            let id = ExtId::new(id);

            if let Some(vtable) = session.dtypes().registry().get(&id) {
                vtable.deserialize(&metadata, storage_dtype).map_err(|e| {
                    de::Error::custom(format!(
                        "failed to deserialize extension dtype {}: {}",
                        id, e
                    ))
                })
            } else if session.allows_unknown() {
                ForeignExtDType::from_parts(id, metadata, storage_dtype).map_err(|e| {
                    de::Error::custom(format!(
                        "failed to deserialize unknown extension dtype: {}",
                        e
                    ))
                })
            } else {
                Err(de::Error::custom(format!(
                    "unknown extension dtype id: {}",
                    id
                )))
            }
        }

        deserializer.deserialize_struct(
            "ExtDType",
            FIELDS,
            ExtDTypeVisitor {
                session: self.session,
            },
        )
    }
}
