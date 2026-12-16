// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::Follow;
use flatbuffers::UOffsetT;
use flatbuffers::WIPOffset;
use flatbuffers::root_unchecked;
use itertools::Itertools;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldDType;
use crate::dtype::FieldNames;
use crate::dtype::MapDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ForeignExtDType;
use crate::dtype::flatbuffers as fb;
use crate::dtype::session::DTypeSessionExt;
use crate::dtype::session::ExtDTypeRegistry;
use crate::flatbuffers::FlatBuffer;
use crate::flatbuffers::FlatBufferInterner;
use crate::flatbuffers::FlatBufferRoot;
use crate::flatbuffers::WriteFlatBuffer;
use crate::flatbuffers::dtype as fbd;

mod verify;

/// A lazily evaluated DType, parsed on access from an underlying flatbuffer.
///
/// Captures only the acyclic [`ExtDTypeRegistry`] handle and unknown-extension flag rather than
/// the full [`VortexSession`], avoiding an [`Arc`] cycle when a `DType` (or `Footer`) is cached
/// inside a session variable and keeping lazy field parsing valid after the session is dropped.
#[derive(Debug, Clone)]
pub(crate) struct ViewedDType {
    /// Underlying flatbuffer
    flatbuffer: FlatBuffer,
    /// Location of the dtype data inside the underlying buffer
    flatbuffer_loc: usize,
    /// Extension dtype registry shared with the session's [`DTypeSession`].
    dtypes: ExtDTypeRegistry,
    /// Whether unknown extension IDs deserialize as foreign placeholders.
    allow_unknown: bool,
}

impl ViewedDType {
    /// Create a [`ViewedDType`] from a buffer, flatbuffer location, and session.
    #[cfg(test)]
    fn from_fb_loc(location: usize, buffer: FlatBuffer, session: &VortexSession) -> Self {
        Self::from_parts(
            location,
            buffer,
            session.dtypes().registry().clone(),
            session.allows_unknown(),
        )
    }

    /// Create a [`ViewedDType`] from pre-extracted session registry state.
    pub(super) fn from_parts(
        location: usize,
        buffer: FlatBuffer,
        dtypes: ExtDTypeRegistry,
        allow_unknown: bool,
    ) -> Self {
        Self {
            flatbuffer: buffer,
            flatbuffer_loc: location,
            dtypes,
            allow_unknown,
        }
    }

    /// Create a child view into the same flatbuffer and extension registry at `location`.
    fn with_loc(&self, location: usize) -> Self {
        Self {
            flatbuffer: self.flatbuffer.clone(),
            flatbuffer_loc: location,
            dtypes: self.dtypes.clone(),
            allow_unknown: self.allow_unknown,
        }
    }

    /// The viewed [`fbd::DType`] instance.
    fn flatbuffer(&self) -> fbd::DType<'_> {
        unsafe { fbd::DType::follow(self.flatbuffer.as_ref(), self.flatbuffer_loc) }
    }
}

impl StructFields {
    /// Creates a new instance from a flatbuffer-defined object and its parent view.
    fn from_fb(fb_struct: fbd::Struct_<'_>, parent: &ViewedDType) -> VortexResult<Self> {
        let names: FieldNames = fb_struct
            .names()
            .ok_or_else(|| vortex_err!("failed to parse struct names from flatbuffer"))?
            .iter()
            .collect();

        let dtypes = fb_struct
            .dtypes()
            .ok_or_else(|| vortex_err!("failed to parse struct dtypes from flatbuffer"))?
            .iter()
            .map(|dt| FieldDType::from(parent.with_loc(dt._tab.loc())))
            .collect::<Vec<_>>();

        if names.len() != dtypes.len() {
            vortex_bail!(
                "length mismatch between struct names ({}) and dtypes ({})",
                names.len(),
                dtypes.len()
            );
        }

        Ok(StructFields::from_fields(names, dtypes))
    }
}

impl UnionVariants {
    /// Creates a new instance from a flatbuffer-defined object and its parent view.
    fn from_fb(fb_union: fbd::Union<'_>, parent: &ViewedDType) -> VortexResult<Self> {
        let names = fb_union
            .names()
            .ok_or_else(|| vortex_err!("failed to parse union names from flatbuffer"))?
            .iter()
            .collect();

        let dtypes = fb_union
            .dtypes()
            .ok_or_else(|| vortex_err!("failed to parse union dtypes from flatbuffer"))?
            .iter()
            .map(|dt| FieldDType::from(parent.with_loc(dt._tab.loc())))
            .collect::<Vec<_>>();

        let type_ids: Vec<u8> = fb_union
            .type_ids()
            .ok_or_else(|| vortex_err!("failed to parse union type_ids from flatbuffer"))?
            .iter()
            .map(i8::cast_unsigned)
            .collect();

        UnionVariants::try_from_fields(names, dtypes, type_ids)
    }
}

impl MapDType {
    /// Creates a map dtype from a flatbuffer-defined object and its parent view.
    fn from_fb(fb_map: fbd::Map<'_>, parent: &ViewedDType) -> VortexResult<Self> {
        let key = fb_map
            .key_type()
            .ok_or_else(|| vortex_err!("failed to parse map key type from flatbuffer"))?;
        let value = fb_map
            .value_type()
            .ok_or_else(|| vortex_err!("failed to parse map value type from flatbuffer"))?;

        MapDType::try_from_fields(
            FieldDType::from(parent.with_loc(key._tab.loc())),
            FieldDType::from(parent.with_loc(value._tab.loc())),
            fb_map.keys_sorted(),
        )
    }
}

impl DType {
    /// Create a [`DType`] from a flatbuffer buffer.
    ///
    /// The whole buffer is verified up front, so lazily parsed fields never fail to parse.
    pub fn from_flatbuffer(buffer: FlatBuffer, session: &VortexSession) -> VortexResult<Self> {
        let dtypes = session.dtypes().registry().clone();
        let allow_unknown = session.allows_unknown();
        verify::verify_dtype(&buffer, &dtypes, allow_unknown)
            .map_err(|e| e.with_context("invalid DType flatbuffer"))?;
        // SAFETY: `verify_dtype` ran the flatbuffers verifier on `buffer`.
        let fb_loc = unsafe { root_unchecked::<fbd::DType>(&buffer) }._tab.loc();
        let view = ViewedDType::from_parts(fb_loc, buffer, dtypes, allow_unknown);
        Self::try_from(view)
    }
}

impl TryFrom<ViewedDType> for DType {
    type Error = VortexError;

    fn try_from(vfdt: ViewedDType) -> Result<Self, Self::Error> {
        let fb = vfdt.flatbuffer();
        match fb.type_type() {
            fb::Type::Null => Ok(Self::Null),
            fb::Type::Bool => Ok(Self::Bool(
                fb.type__as_bool()
                    .ok_or_else(|| vortex_err!("failed to parse bool from flatbuffer"))?
                    .nullable()
                    .into(),
            )),
            fb::Type::Primitive => {
                let fb_primitive = fb
                    .type__as_primitive()
                    .ok_or_else(|| vortex_err!("failed to parse primitive from flatbuffer"))?;
                Ok(Self::Primitive(
                    fb_primitive.ptype().try_into()?,
                    fb_primitive.nullable().into(),
                ))
            }
            fb::Type::Decimal => {
                let fb_decimal = fb
                    .type__as_decimal()
                    .ok_or_else(|| vortex_err!("failed to parse decimal dtype from flatbuffer"))?;
                Ok(Self::Decimal(
                    DecimalDType::try_new(fb_decimal.precision(), fb_decimal.scale())?,
                    fb_decimal.nullable().into(),
                ))
            }
            fb::Type::Utf8 => Ok(Self::Utf8(
                fb.type__as_utf_8()
                    .ok_or_else(|| vortex_err!("failed to parse utf-8 from flatbuffer"))?
                    .nullable()
                    .into(),
            )),
            fb::Type::Binary => Ok(Self::Binary(
                fb.type__as_binary()
                    .ok_or_else(|| vortex_err!("failed to parse binary from flatbuffer"))?
                    .nullable()
                    .into(),
            )),
            fb::Type::FixedSizeBinary => {
                let fb_fsb = fb.type__as_fixed_size_binary().ok_or_else(|| {
                    vortex_err!("failed to parse fixed-size binary from flatbuffer")
                })?;
                Ok(Self::FixedSizeBinary(
                    fb_fsb.size(),
                    fb_fsb.nullable().into(),
                ))
            }
            fb::Type::List => {
                let fb_list = fb
                    .type__as_list()
                    .ok_or_else(|| vortex_err!("failed to parse list from flatbuffer"))?;

                let list_element = fb_list.element_type().ok_or_else(|| {
                    vortex_err!("failed to parse list element type from flatbuffer")
                })?;
                let element_dtype = Self::try_from(vfdt.with_loc(list_element._tab.loc()))?;
                Ok(Self::List(
                    Arc::new(element_dtype),
                    fb_list.nullable().into(),
                ))
            }
            fb::Type::FixedSizeList => {
                let fb_fixed_size_list = fb.type__as_fixed_size_list().ok_or_else(|| {
                    vortex_err!("failed to parse fixed-size list from flatbuffer")
                })?;

                let list_element = fb_fixed_size_list.element_type().ok_or_else(|| {
                    vortex_err!("failed to parse list element type from flatbuffer")
                })?;
                let element_dtype = Self::try_from(vfdt.with_loc(list_element._tab.loc()))?;
                Ok(Self::FixedSizeList(
                    Arc::new(element_dtype),
                    fb_fixed_size_list.size(),
                    fb_fixed_size_list.nullable().into(),
                ))
            }
            fb::Type::Map => {
                let fb_map = fb
                    .type__as_map()
                    .ok_or_else(|| vortex_err!("failed to parse map from flatbuffer"))?;
                let map = MapDType::from_fb(fb_map, &vfdt)?;
                Ok(Self::Map(map, fb_map.nullable().into()))
            }
            fb::Type::Struct_ => {
                let fb_struct = fb
                    .type__as_struct_()
                    .ok_or_else(|| vortex_err!("failed to parse struct from flatbuffer"))?;
                let struct_dtype = StructFields::from_fb(fb_struct, &vfdt)?;

                Ok(Self::Struct(struct_dtype, fb_struct.nullable().into()))
            }
            fb::Type::Union => {
                let fb_union = fb
                    .type__as_union()
                    .ok_or_else(|| vortex_err!("failed to parse union from flatbuffer"))?;
                let variants = UnionVariants::from_fb(fb_union, &vfdt)?;
                Ok(Self::Union(variants, fb_union.nullable().into()))
            }
            fb::Type::Variant => {
                let fb_variant = fb
                    .type__as_variant()
                    .ok_or_else(|| vortex_err!("failed to parse variant from flatbuffer"))?;
                Ok(Self::Variant(fb_variant.nullable().into()))
            }
            fb::Type::Extension => {
                let fb_ext = fb
                    .type__as_extension()
                    .ok_or_else(|| vortex_err!("failed to parse extension from flatbuffer"))?;
                #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
                let id =
                    ExtId::new(fb_ext.id().ok_or_else(|| {
                        vortex_err!("failed to parse extension id from flatbuffer")
                    })?);
                let storage_dtype = fb_ext.storage_dtype().ok_or_else(|| {
                    vortex_err!("storage_dtype must be present on DType fbs message")
                })?;
                let storage_view = vfdt.with_loc(storage_dtype._tab.loc());
                let storage_dtype = DType::try_from(storage_view)
                    .map_err(|e| e.with_context("failed to create DType from fbs message"))?;

                let metadata = fb_ext
                    .metadata()
                    .ok_or_else(|| {
                        vortex_err!("failed to parse extension metadata from flatbuffer")
                    })?
                    .bytes();
                let ext_dtype = if let Some(vtable) = vfdt.dtypes.get(&id) {
                    vtable.deserialize(metadata, storage_dtype)?
                } else if vfdt.allow_unknown {
                    ForeignExtDType::from_parts(id, metadata.to_vec(), storage_dtype)?
                } else {
                    return Err(vortex_err!("No such DType extension ID: {}", id));
                };

                Ok(Self::Extension(ext_dtype))
            }
            _ => Err(vortex_err!("Unknown DType variant")),
        }
    }
}

impl FlatBufferRoot for DType {}

impl WriteFlatBuffer for DType {
    type Target<'a> = fb::DType<'a>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        Interner::default().write_dtype(fbb, self)
    }
}

/// A `DType` table, identified by the offsets of its already interned children.
#[derive(PartialEq, Eq, Hash)]
enum DTypeKey {
    Null,
    Bool(Nullability),
    Primitive(PType, Nullability),
    Decimal(DecimalDType, Nullability),
    Utf8(Nullability),
    Binary(Nullability),
    FixedSizeBinary(u32, Nullability),
    List(UOffsetT, Nullability),
    FixedSizeList(UOffsetT, u32, Nullability),
    Map(UOffsetT, UOffsetT, bool, Nullability),
    Struct(UOffsetT, UOffsetT, Nullability),
    Union(UOffsetT, UOffsetT, UOffsetT, Nullability),
    Variant(Nullability),
    Extension(UOffsetT, UOffsetT, UOffsetT),
}

/// Writes every distinct `DType` table once per builder, sharing strings and vectors through a
/// [`FlatBufferInterner`].
///
/// Children are interned before their parent, so equal subtrees have equal offsets and each key
/// hashes in time proportional to its own fan-out.
#[derive(Default)]
struct Interner {
    dtypes: HashMap<DTypeKey, UOffsetT>,
    shared: FlatBufferInterner,
}

impl Interner {
    fn write_dtype<'fb>(
        &mut self,
        fbb: &mut FlatBufferBuilder<'fb>,
        dtype: &DType,
    ) -> VortexResult<WIPOffset<fb::DType<'fb>>> {
        let key = match dtype {
            DType::Null => DTypeKey::Null,
            DType::Bool(n) => DTypeKey::Bool(*n),
            DType::Primitive(ptype, n) => DTypeKey::Primitive(*ptype, *n),
            DType::Decimal(dt, n) => DTypeKey::Decimal(*dt, *n),
            DType::Utf8(n) => DTypeKey::Utf8(*n),
            DType::Binary(n) => DTypeKey::Binary(*n),
            DType::FixedSizeBinary(size, n) => DTypeKey::FixedSizeBinary(*size, *n),
            DType::Variant(n) => DTypeKey::Variant(*n),
            DType::List(edt, n) => DTypeKey::List(self.write_dtype(fbb, edt)?.value(), *n),
            DType::FixedSizeList(edt, size, n) => {
                DTypeKey::FixedSizeList(self.write_dtype(fbb, edt)?.value(), *size, *n)
            }
            DType::Map(map, n) => DTypeKey::Map(
                self.write_dtype(fbb, &map.key_dtype())?.value(),
                self.write_dtype(fbb, &map.value_dtype())?.value(),
                map.keys_sorted(),
                *n,
            ),
            DType::Struct(st, n) => DTypeKey::Struct(
                self.write_names(fbb, st.names()),
                self.write_dtypes(fbb, st.fields())?,
                *n,
            ),
            DType::Union(uv, n) => {
                // The FlatBuffers schema retains its original signed byte wire type for backwards
                // compatibility. Reinterpreting the bits preserves the full u8 tag range.
                DTypeKey::Union(
                    self.write_names(fbb, uv.names()),
                    self.write_dtypes(fbb, uv.variants())?,
                    self.shared.write_bytes(fbb, uv.type_ids()),
                    *n,
                )
            }
            DType::Extension(ext) => DTypeKey::Extension(
                self.shared.write_string(fbb, ext.id().as_ref()),
                self.write_dtype(fbb, ext.storage_dtype())?.value(),
                self.shared.write_bytes(fbb, &ext.serialize_metadata()?),
            ),
        };

        if let Some(&offset) = self.dtypes.get(&key) {
            return Ok(WIPOffset::new(offset));
        }
        let offset = write_dtype_table(fbb, &key);
        self.dtypes.insert(key, offset.value());
        Ok(offset)
    }

    fn write_dtypes<'fb>(
        &mut self,
        fbb: &mut FlatBufferBuilder<'fb>,
        dtypes: impl Iterator<Item = DType>,
    ) -> VortexResult<UOffsetT> {
        let offsets = dtypes
            .map(|dtype| Ok(self.write_dtype(fbb, &dtype)?.value()))
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(self.shared.write_offsets(fbb, &offsets))
    }

    fn write_names(&mut self, fbb: &mut FlatBufferBuilder<'_>, names: &FieldNames) -> UOffsetT {
        let offsets = names
            .iter()
            .map(|name| self.shared.write_string(fbb, name.as_ref()))
            .collect_vec();
        self.shared.write_offsets(fbb, &offsets)
    }
}

fn write_dtype_table<'fb>(
    fbb: &mut FlatBufferBuilder<'fb>,
    key: &DTypeKey,
) -> WIPOffset<fb::DType<'fb>> {
    let (type_type, type_) = match *key {
        DTypeKey::Null => (
            fb::Type::Null,
            fb::Null::create(fbb, &fb::NullArgs {}).as_union_value(),
        ),
        DTypeKey::Bool(n) => (
            fb::Type::Bool,
            fb::Bool::create(fbb, &fb::BoolArgs { nullable: n.into() }).as_union_value(),
        ),
        DTypeKey::Primitive(ptype, n) => (
            fb::Type::Primitive,
            fb::Primitive::create(
                fbb,
                &fb::PrimitiveArgs {
                    ptype: ptype.into(),
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Decimal(dt, n) => (
            fb::Type::Decimal,
            fb::Decimal::create(
                fbb,
                &fb::DecimalArgs {
                    precision: dt.precision(),
                    scale: dt.scale(),
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Utf8(n) => (
            fb::Type::Utf8,
            fb::Utf8::create(fbb, &fb::Utf8Args { nullable: n.into() }).as_union_value(),
        ),
        DTypeKey::Binary(n) => (
            fb::Type::Binary,
            fb::Binary::create(fbb, &fb::BinaryArgs { nullable: n.into() }).as_union_value(),
        ),
        DTypeKey::FixedSizeBinary(size, n) => (
            fb::Type::FixedSizeBinary,
            fb::FixedSizeBinary::create(
                fbb,
                &fb::FixedSizeBinaryArgs {
                    size,
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Variant(n) => (
            fb::Type::Variant,
            fb::Variant::create(fbb, &fb::VariantArgs { nullable: n.into() }).as_union_value(),
        ),
        DTypeKey::List(element_type, n) => (
            fb::Type::List,
            fb::List::create(
                fbb,
                &fb::ListArgs {
                    element_type: Some(WIPOffset::new(element_type)),
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::FixedSizeList(element_type, size, n) => (
            fb::Type::FixedSizeList,
            fb::FixedSizeList::create(
                fbb,
                &fb::FixedSizeListArgs {
                    element_type: Some(WIPOffset::new(element_type)),
                    size,
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Map(key_type, value_type, keys_sorted, n) => (
            fb::Type::Map,
            fb::Map::create(
                fbb,
                &fb::MapArgs {
                    key_type: Some(WIPOffset::new(key_type)),
                    value_type: Some(WIPOffset::new(value_type)),
                    keys_sorted,
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Struct(names, dtypes, n) => (
            fb::Type::Struct_,
            fb::Struct_::create(
                fbb,
                &fb::Struct_Args {
                    names: Some(WIPOffset::new(names)),
                    dtypes: Some(WIPOffset::new(dtypes)),
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Union(names, dtypes, type_ids, n) => (
            fb::Type::Union,
            fb::Union::create(
                fbb,
                &fb::UnionArgs {
                    names: Some(WIPOffset::new(names)),
                    dtypes: Some(WIPOffset::new(dtypes)),
                    type_ids: Some(WIPOffset::new(type_ids)),
                    nullable: n.into(),
                },
            )
            .as_union_value(),
        ),
        DTypeKey::Extension(id, storage_dtype, metadata) => (
            fb::Type::Extension,
            fb::Extension::create(
                fbb,
                &fb::ExtensionArgs {
                    id: Some(WIPOffset::new(id)),
                    storage_dtype: Some(WIPOffset::new(storage_dtype)),
                    metadata: Some(WIPOffset::new(metadata)),
                },
            )
            .as_union_value(),
        ),
    };
    fb::DType::create(
        fbb,
        &fb::DTypeArgs {
            type_type,
            type_: Some(type_),
        },
    )
}

impl From<PType> for fb::PType {
    fn from(value: PType) -> Self {
        match value {
            PType::U8 => Self::U8,
            PType::U16 => Self::U16,
            PType::U32 => Self::U32,
            PType::U64 => Self::U64,
            PType::I8 => Self::I8,
            PType::I16 => Self::I16,
            PType::I32 => Self::I32,
            PType::I64 => Self::I64,
            PType::F16 => Self::F16,
            PType::F32 => Self::F32,
            PType::F64 => Self::F64,
        }
    }
}

impl TryFrom<fb::PType> for PType {
    type Error = VortexError;

    fn try_from(value: fb::PType) -> Result<Self, Self::Error> {
        Ok(match value {
            fb::PType::U8 => Self::U8,
            fb::PType::U16 => Self::U16,
            fb::PType::U32 => Self::U32,
            fb::PType::U64 => Self::U64,
            fb::PType::I8 => Self::I8,
            fb::PType::I16 => Self::I16,
            fb::PType::I32 => Self::I32,
            fb::PType::I64 => Self::I64,
            fb::PType::F16 => Self::F16,
            fb::PType::F32 => Self::F32,
            fb::PType::F64 => Self::F64,
            _ => vortex_bail!(
                "flatbuffer Primitive ptype must be a known PType, got {}",
                value.0
            ),
        })
    }
}

#[cfg(test)]
mod test {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use flatbuffers::FlatBufferBuilder;
    use flatbuffers::WIPOffset;
    use flatbuffers::root;
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::SessionVar;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_utils::aliases::hash_set::HashSet;

    use crate::EmptyMetadata;
    use crate::dtype::DType;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::dtype::extension::ExtDType;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ExtVTable;
    use crate::dtype::extension::ForeignExtDType;
    use crate::dtype::flatbuffers as fb;
    use crate::dtype::generate::draw_dtype;
    use crate::dtype::nullability::Nullability;
    use crate::dtype::serde::flatbuffers::ViewedDType;
    use crate::dtype::session::DTypeSession;
    use crate::dtype::session::DTypeSessionExt;
    use crate::dtype::test::SESSION;
    use crate::flatbuffers::FlatBuffer;
    use crate::flatbuffers::WriteFlatBuffer;
    use crate::flatbuffers::WriteFlatBufferExt;
    use crate::scalar::ScalarValue;

    fn roundtrip_dtype(dtype: DType) {
        let bytes = dtype.write_flatbuffer_bytes().unwrap();
        let root_fb = root::<fb::DType>(&bytes).unwrap();
        let view = ViewedDType::from_fb_loc(
            root_fb._tab.loc(),
            FlatBuffer::from(bytes.clone()),
            &SESSION,
        );

        let deserialized = DType::try_from(view).unwrap();
        assert_eq!(dtype, deserialized);
    }

    #[test]
    fn equal_subtrees_are_written_once() -> VortexResult<()> {
        let leaf = DType::Primitive(PType::I64, Nullability::NonNullable);
        let inner: DType = DType::Struct(
            (0..100).map(|i| (format!("f{i}"), leaf.clone())).collect(),
            Nullability::NonNullable,
        );
        let outer = DType::Struct(
            (0..1000)
                .map(|i| (format!("c{i}"), inner.clone()))
                .collect(),
            Nullability::Nullable,
        );

        let inner_len = inner.write_flatbuffer_bytes()?.len();
        let bytes = outer.write_flatbuffer_bytes()?;
        // Each repeated field costs only its name and offsets, not another copy of `inner`.
        assert!(
            bytes.len() < inner_len + 1000 * 32,
            "outer {} bytes, inner {inner_len} bytes",
            bytes.len()
        );

        let fb_struct = root::<fb::DType>(&bytes)?
            .type__as_struct_()
            .ok_or_else(|| vortex_err!("expected struct"))?;
        let locs = fb_struct
            .dtypes()
            .ok_or_else(|| vortex_err!("expected dtypes"))?
            .iter()
            .map(|dt| dt._tab.loc())
            .collect::<HashSet<_>>();
        assert_eq!(locs.len(), 1);

        assert_eq!(
            DType::from_flatbuffer(FlatBuffer::from(bytes), &SESSION)?,
            outer
        );
        Ok(())
    }

    #[test]
    fn equal_subtrees_are_shared_across_depths() -> VortexResult<()> {
        let common = DType::struct_(
            [
                ("x", DType::Utf8(Nullability::Nullable)),
                ("y", DType::Primitive(PType::F64, Nullability::NonNullable)),
            ],
            Nullability::Nullable,
        );
        let depth = 20;
        let mut dtype = DType::struct_([("b", common.clone())], Nullability::NonNullable);
        for _ in 0..depth {
            dtype = DType::struct_(
                [("a", dtype), ("b", common.clone())],
                Nullability::NonNullable,
            );
        }

        let bytes = dtype.write_flatbuffer_bytes()?;
        let mut node = root::<fb::DType>(&bytes)?;
        let mut common_locs = HashSet::new();
        loop {
            let fields = node
                .type__as_struct_()
                .and_then(|st| st.dtypes())
                .ok_or_else(|| vortex_err!("expected struct"))?;
            common_locs.insert(fields.get(fields.len() - 1)._tab.loc());
            if fields.len() == 1 {
                break;
            }
            node = fields.get(0);
        }
        assert_eq!(common_locs.len(), 1);

        assert_eq!(
            DType::from_flatbuffer(FlatBuffer::from(bytes), &SESSION)?,
            dtype
        );
        Ok(())
    }

    fn make_basic_union() -> DType {
        DType::Union(
            UnionVariants::new(
                ["int", "str"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Utf8(Nullability::NonNullable),
                ],
            )
            .unwrap(),
            Nullability::NonNullable,
        )
    }

    #[test]
    fn test_union_round_trip_flatbuffer() {
        roundtrip_dtype(make_basic_union());
    }

    #[test]
    fn test_union_round_trip_flatbuffer_with_nullable_variant() {
        let dtype = DType::Union(
            UnionVariants::new(
                ["null_variant", "str"].into(),
                vec![DType::Null, DType::Utf8(Nullability::NonNullable)],
            )
            .unwrap(),
            Nullability::NonNullable,
        );
        roundtrip_dtype(dtype);
    }

    #[test]
    fn test_union_round_trip_flatbuffer_with_type_id_indirection() {
        let dtype = DType::Union(
            UnionVariants::try_new(
                ["a", "b", "c"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Utf8(Nullability::NonNullable),
                    DType::Bool(Nullability::NonNullable),
                ],
                vec![0, 5, u8::MAX],
            )
            .unwrap(),
            Nullability::Nullable,
        );

        let bytes = dtype.write_flatbuffer_bytes().unwrap();
        let root_fb = root::<fb::DType>(&bytes).unwrap();
        let view = ViewedDType::from_fb_loc(
            root_fb._tab.loc(),
            FlatBuffer::from(bytes.clone()),
            &SESSION,
        );

        let deserialized = DType::try_from(view).unwrap();
        assert_eq!(dtype, deserialized);
        let DType::Union(uv, _) = &deserialized else {
            panic!("Expected Union");
        };
        assert_eq!(uv.type_ids(), &[0, 5, u8::MAX]);
    }

    #[test]
    fn test_nested_union_round_trip_flatbuffer() {
        let inner_union = make_basic_union();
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

        roundtrip_dtype(outer_union);
    }

    /// A `UnionVariants` parsed lazily from a flatbuffer must compare equal to its eager
    /// counterpart.
    #[test]
    fn test_union_viewed_dtype_equality() {
        let eager = make_basic_union();

        let bytes = eager.write_flatbuffer_bytes().unwrap();
        let root_fb = root::<fb::DType>(&bytes).unwrap();
        let view = ViewedDType::from_fb_loc(
            root_fb._tab.loc(),
            FlatBuffer::from(bytes.clone()),
            &SESSION,
        );

        let viewed = DType::try_from(view).unwrap();
        assert_eq!(eager, viewed);
        assert_eq!(viewed, eager);
    }

    #[test]
    fn test_struct_malformed_flatbuffer() {
        let mut fbb = FlatBufferBuilder::new();
        let names = fbb.create_vector::<WIPOffset<&str>>(&[]);
        let dtype_offsets = (0..3)
            .map(|_| {
                DType::Primitive(PType::I32, Nullability::NonNullable)
                    .write_flatbuffer(&mut fbb)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let dtypes = fbb.create_vector(&dtype_offsets);

        let struct_table = fb::Struct_::create(
            &mut fbb,
            &fb::Struct_Args {
                names: Some(names),
                dtypes: Some(dtypes),
                nullable: false,
            },
        );

        let dtype = fb::DType::create(
            &mut fbb,
            &fb::DTypeArgs {
                type_type: fb::Type::Struct_,
                type_: Some(struct_table.as_union_value()),
            },
        );
        fbb.finish_minimal(dtype);
        let (vec, start) = fbb.collapse();
        let end = vec.len();
        let buffer = FlatBuffer::align_from(ByteBuffer::from(vec).slice(start..end));

        let root_fb = root::<fb::DType>(&buffer).unwrap();
        let view = ViewedDType::from_fb_loc(root_fb._tab.loc(), buffer, &SESSION);

        let result = DType::try_from(view);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("length mismatch"));
    }

    /// A malformed flatbuffer (here, `dtypes.len() != type_ids.len()`) must round-trip
    /// to `Err`, not panic.
    #[test]
    fn test_union_malformed_flatbuffer_errors() {
        use flatbuffers::FlatBufferBuilder;
        use vortex_buffer::ByteBuffer;

        use crate::flatbuffers::WriteFlatBuffer;

        let mut fbb = FlatBufferBuilder::new();

        // Build a Union with 2 names + 2 dtypes but only 1 type_id.
        let name_a = fbb.create_string("a");
        let name_b = fbb.create_string("b");
        let names = fbb.create_vector(&[name_a, name_b]);

        let dtype_a = DType::Primitive(PType::I32, Nullability::NonNullable)
            .write_flatbuffer(&mut fbb)
            .unwrap();
        let dtype_b = DType::Utf8(Nullability::NonNullable)
            .write_flatbuffer(&mut fbb)
            .unwrap();
        let dtypes = fbb.create_vector(&[dtype_a, dtype_b]);

        let type_ids = fbb.create_vector::<i8>(&[0]);

        let union_table = fb::Union::create(
            &mut fbb,
            &fb::UnionArgs {
                names: Some(names),
                dtypes: Some(dtypes),
                type_ids: Some(type_ids),
                nullable: false,
            },
        );

        let dtype = fb::DType::create(
            &mut fbb,
            &fb::DTypeArgs {
                type_type: fb::Type::Union,
                type_: Some(union_table.as_union_value()),
            },
        );
        fbb.finish_minimal(dtype);
        let (vec, start) = fbb.collapse();
        let end = vec.len();
        let buffer = FlatBuffer::align_from(ByteBuffer::from(vec).slice(start..end));

        let root_fb = root::<fb::DType>(&buffer).unwrap();
        let view = ViewedDType::from_fb_loc(root_fb._tab.loc(), buffer, &SESSION);

        let result = DType::try_from(view);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("length mismatch"));
    }

    fn finish(mut fbb: FlatBufferBuilder<'_>, root: WIPOffset<fb::DType<'_>>) -> FlatBuffer {
        fbb.finish_minimal(root);
        let (vec, start) = fbb.collapse();
        let end = vec.len();
        FlatBuffer::align_from(ByteBuffer::from(vec).slice(start..end))
    }

    fn dtype_table<'fb>(
        fbb: &mut FlatBufferBuilder<'fb>,
        type_type: fb::Type,
        type_: WIPOffset<flatbuffers::UnionWIPOffset>,
    ) -> WIPOffset<fb::DType<'fb>> {
        fb::DType::create(
            fbb,
            &fb::DTypeArgs {
                type_type,
                type_: Some(type_),
            },
        )
    }

    fn bad_ptype<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let primitive = fb::Primitive::create(
            fbb,
            &fb::PrimitiveArgs {
                ptype: fb::PType(200),
                nullable: false,
            },
        );
        dtype_table(fbb, fb::Type::Primitive, primitive.as_union_value())
    }

    fn bad_decimal<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let decimal = fb::Decimal::create(
            fbb,
            &fb::DecimalArgs {
                precision: 0,
                scale: 0,
                nullable: false,
            },
        );
        dtype_table(fbb, fb::Type::Decimal, decimal.as_union_value())
    }

    fn unknown_variant<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let null = fb::Null::create(fbb, &fb::NullArgs {});
        dtype_table(fbb, fb::Type(200), null.as_union_value())
    }

    fn missing_list_element<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let list = fb::List::create(
            fbb,
            &fb::ListArgs {
                element_type: None,
                nullable: false,
            },
        );
        dtype_table(fbb, fb::Type::List, list.as_union_value())
    }

    fn nullable_map_key<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let key = DType::Utf8(Nullability::Nullable)
            .write_flatbuffer(fbb)
            .unwrap();
        let value = DType::Utf8(Nullability::Nullable)
            .write_flatbuffer(fbb)
            .unwrap();
        let map = fb::Map::create(
            fbb,
            &fb::MapArgs {
                key_type: Some(key),
                value_type: Some(value),
                keys_sorted: false,
                nullable: false,
            },
        );
        dtype_table(fbb, fb::Type::Map, map.as_union_value())
    }

    fn duplicate_union_type_ids<'fb>(
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> WIPOffset<fb::DType<'fb>> {
        let name_a = fbb.create_string("a");
        let name_b = fbb.create_string("b");
        let names = fbb.create_vector(&[name_a, name_b]);
        let dtype_a = DType::Bool(Nullability::Nullable)
            .write_flatbuffer(fbb)
            .unwrap();
        let dtype_b = DType::Utf8(Nullability::Nullable)
            .write_flatbuffer(fbb)
            .unwrap();
        let dtypes = fbb.create_vector(&[dtype_a, dtype_b]);
        let type_ids = fbb.create_vector::<i8>(&[3, 3]);
        let union = fb::Union::create(
            fbb,
            &fb::UnionArgs {
                names: Some(names),
                dtypes: Some(dtypes),
                type_ids: Some(type_ids),
                nullable: false,
            },
        );
        dtype_table(fbb, fb::Type::Union, union.as_union_value())
    }

    fn unknown_extension<'fb>(fbb: &mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>> {
        let id = fbb.create_string("vortex.test.unregistered");
        let storage = DType::Primitive(PType::I64, Nullability::Nullable)
            .write_flatbuffer(fbb)
            .unwrap();
        let metadata = fbb.create_vector::<u8>(&[]);
        let ext = fb::Extension::create(
            fbb,
            &fb::ExtensionArgs {
                id: Some(id),
                storage_dtype: Some(storage),
                metadata: Some(metadata),
            },
        );
        dtype_table(fbb, fb::Type::Extension, ext.as_union_value())
    }

    type Corrupt = for<'fb> fn(&mut FlatBufferBuilder<'fb>) -> WIPOffset<fb::DType<'fb>>;

    const CORRUPTIONS: [(Corrupt, &str); 7] = [
        (bad_ptype, "must be a known PType"),
        (bad_decimal, "decimal precision"),
        (unknown_variant, "Unknown DType variant"),
        (missing_list_element, "list element type"),
        (nullable_map_key, "map key dtype must be non-nullable"),
        (duplicate_union_type_ids, "type_ids must be distinct"),
        (unknown_extension, "No such DType extension ID"),
    ];

    type OffsetVector<'fb, T> =
        WIPOffset<flatbuffers::Vector<'fb, flatbuffers::ForwardsUOffset<T>>>;

    /// Writes `inner` at a random position among `dtypes` valid siblings, with names `{prefix}{i}`.
    fn with_siblings<'fb>(
        tc: &TestCase,
        fbb: &mut FlatBufferBuilder<'fb>,
        inner: WIPOffset<fb::DType<'fb>>,
        prefix: &str,
    ) -> (
        OffsetVector<'fb, &'fb str>,
        OffsetVector<'fb, fb::DType<'fb>>,
        usize,
    ) {
        let nsiblings = tc.draw(gs::integers::<usize>().max_value(2));
        let mut dtypes: Vec<_> = (0..nsiblings)
            .map(|_| {
                draw_dtype(tc, 1)
                    .write_flatbuffer(fbb)
                    .vortex_expect("serialize dtype")
            })
            .collect();
        dtypes.insert(tc.draw(gs::integers::<usize>().max_value(nsiblings)), inner);
        let names: Vec<_> = (0..dtypes.len())
            .map(|i| fbb.create_string(&format!("{prefix}{i}")))
            .collect();
        (
            fbb.create_vector(&names),
            fbb.create_vector(&dtypes),
            dtypes.len(),
        )
    }

    /// Wraps `inner` in a random valid container.
    fn wrap<'fb>(
        tc: &TestCase,
        fbb: &mut FlatBufferBuilder<'fb>,
        inner: WIPOffset<fb::DType<'fb>>,
    ) -> WIPOffset<fb::DType<'fb>> {
        let nullable = tc.draw(gs::booleans());
        match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => {
                let (names, dtypes, _) = with_siblings(tc, fbb, inner, "f");
                let struct_ = fb::Struct_::create(
                    fbb,
                    &fb::Struct_Args {
                        names: Some(names),
                        dtypes: Some(dtypes),
                        nullable,
                    },
                );
                dtype_table(fbb, fb::Type::Struct_, struct_.as_union_value())
            }
            1 => {
                let (names, dtypes, n) = with_siblings(tc, fbb, inner, "v");
                let ids: Vec<i8> = (0..n)
                    .map(|i| i8::try_from(i).vortex_expect("few variants"))
                    .collect();
                let type_ids = fbb.create_vector(&ids);
                let union = fb::Union::create(
                    fbb,
                    &fb::UnionArgs {
                        names: Some(names),
                        dtypes: Some(dtypes),
                        type_ids: Some(type_ids),
                        nullable,
                    },
                );
                dtype_table(fbb, fb::Type::Union, union.as_union_value())
            }
            2 => {
                let list = fb::List::create(
                    fbb,
                    &fb::ListArgs {
                        element_type: Some(inner),
                        nullable,
                    },
                );
                dtype_table(fbb, fb::Type::List, list.as_union_value())
            }
            3 => {
                let list = fb::FixedSizeList::create(
                    fbb,
                    &fb::FixedSizeListArgs {
                        element_type: Some(inner),
                        size: tc.draw(gs::integers::<u32>()),
                        nullable,
                    },
                );
                dtype_table(fbb, fb::Type::FixedSizeList, list.as_union_value())
            }
            _ => {
                let key = DType::Primitive(PType::I32, Nullability::NonNullable)
                    .write_flatbuffer(fbb)
                    .vortex_expect("serialize dtype");
                let map = fb::Map::create(
                    fbb,
                    &fb::MapArgs {
                        key_type: Some(key),
                        value_type: Some(inner),
                        keys_sorted: tc.draw(gs::booleans()),
                        nullable,
                    },
                );
                dtype_table(fbb, fb::Type::Map, map.as_union_value())
            }
        }
    }

    /// A corrupt dtype nested in random valid containers must fail `from_flatbuffer`, including
    /// below lazily parsed fields.
    #[vortex_hegel::test(test_cases = 500)]
    fn nested_corruption_fails_up_front(tc: TestCase) {
        let (corrupt, message) =
            CORRUPTIONS[tc.draw(gs::integers::<usize>().max_value(CORRUPTIONS.len() - 1))];
        let mut fbb = FlatBufferBuilder::new();
        let mut dtype = corrupt(&mut fbb);
        for _ in 0..tc.draw(gs::integers::<usize>().min_value(1).max_value(3)) {
            dtype = wrap(&tc, &mut fbb, dtype);
        }

        let err = DType::from_flatbuffer(finish(fbb, dtype), &SESSION).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }

    fn parse_all(dtype: &DType) {
        match dtype {
            DType::Struct(fields, _) => fields.fields().for_each(|field| parse_all(&field)),
            DType::Union(variants, _) => variants.variants().for_each(|v| parse_all(&v)),
            DType::Map(map, _) => {
                parse_all(&map.key_dtype());
                parse_all(&map.value_dtype());
            }
            DType::List(element, _) | DType::FixedSizeList(element, ..) => parse_all(element),
            DType::Extension(ext) => parse_all(ext.storage_dtype()),
            _ => {}
        }
    }

    /// Every bit flip of a serialized struct dtype that `from_flatbuffer` accepts must parse
    /// completely, including its lazily parsed fields.
    #[vortex_hegel::test(test_cases = 1000)]
    fn accepted_corruptions_parse_completely(tc: TestCase) {
        let nfields = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        let dtype = DType::struct_(
            (0..nfields).map(|i| (format!("f{i}"), draw_dtype(&tc, 2))),
            Nullability::NonNullable,
        );
        let mut bytes = dtype
            .write_flatbuffer_bytes()
            .vortex_expect("serialize dtype")
            .as_ref()
            .to_vec();
        for _ in 0..tc.draw(gs::integers::<usize>().min_value(1).max_value(4)) {
            let pos = tc.draw(gs::integers::<usize>().max_value(bytes.len() - 1));
            bytes[pos] ^= 1 << tc.draw(gs::integers::<u8>().max_value(7));
        }

        let buffer = FlatBuffer::align_from(ByteBuffer::from(bytes));
        if let Ok(parsed) = DType::from_flatbuffer(buffer, &SESSION) {
            parse_all(&parsed);
        }
    }

    #[test]
    fn test_unknown_ptype_from_flatbuffer() {
        let result = PType::try_from(fb::PType(11));
        assert!(result.is_err_and(|err| {
            err.to_string()
                .contains("flatbuffer Primitive ptype must be a known PType, got 11")
        }));
    }

    #[test]
    fn viewed_dtype_does_not_retain_session_and_parses_after_session_drop() -> VortexResult<()> {
        #[derive(Debug)]
        struct CachedDTypeVar {
            _dtype: DType,
            alive: Arc<AtomicUsize>,
        }

        impl Drop for CachedDTypeVar {
            fn drop(&mut self) {
                self.alive.fetch_sub(1, Ordering::SeqCst);
            }
        }

        impl SessionVar for CachedDTypeVar {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        let expected = DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::NonNullable,
        );
        let bytes = expected.write_flatbuffer_bytes()?;

        let alive = Arc::new(AtomicUsize::new(1));
        let parsed = {
            let session = VortexSession::empty().with::<DTypeSession>();
            let parsed = DType::from_flatbuffer(FlatBuffer::from(bytes), &session)?;
            // Storing the viewed DType inside a `SessionVar` must not create a reference cycle.
            session.register(CachedDTypeVar {
                _dtype: parsed.clone(),
                alive: Arc::clone(&alive),
            });
            parsed
        };

        assert_eq!(
            alive.load(Ordering::SeqCst),
            0,
            "session holding a viewed DType must drop immediately"
        );
        // Lazy field parsing and equality still succeed after the session has been dropped.
        assert_eq!(parsed, expected);
        Ok(())
    }

    #[test]
    fn viewed_dtype_observes_post_parse_extension_registration() -> VortexResult<()> {
        #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
        struct LateExt;

        impl ExtVTable for LateExt {
            type Metadata = EmptyMetadata;
            type StoredMetadata = EmptyMetadata;
            type NativeValue<'a> = &'a ScalarValue;

            fn id(&self) -> ExtId {
                static ID: CachedId = CachedId::new("vortex.test.late_ext");
                *ID
            }

            fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
                Ok(Vec::new())
            }

            fn deserialize_metadata(&self, _metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
                Ok(EmptyMetadata)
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
                Ok(storage_value)
            }
        }

        let ext = ExtDType::<LateExt>::try_new(EmptyMetadata, Nullability::NonNullable)?;
        let expected = DType::Struct(
            StructFields::from_iter([("ext", DType::Extension(ext.erased()))]),
            Nullability::NonNullable,
        );
        let bytes = expected.write_flatbuffer_bytes()?;

        // Parse on an empty session with `allow_unknown` before `DTypeSession` is initialized.
        let session = VortexSession::empty();
        session.allow_unknown();
        let parsed = DType::from_flatbuffer(FlatBuffer::from(bytes), &session)?;

        // Register the extension dtype after parsing, before lazy field access.
        session.dtypes().register(LateExt);
        let field = parsed
            .as_struct_fields_opt()
            .vortex_expect("struct dtype")
            .field_by_index(0)
            .vortex_expect("ext field");
        let DType::Extension(resolved) = field else {
            panic!("expected extension dtype, got {field:?}");
        };
        assert!(!resolved.is::<ForeignExtDType>());
        assert!(resolved.is::<LateExt>());
        Ok(())
    }
}
