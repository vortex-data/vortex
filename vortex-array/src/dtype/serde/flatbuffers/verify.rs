// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Verification of a whole `DType` flatbuffer, so its lazily parsed children never fail to parse.

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use super::Fields;
use super::parse_dtype;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldNames;
use crate::dtype::PType;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ForeignExtDType;
use crate::dtype::flatbuffers as fb;
use crate::dtype::session::DTypeSessionExt;
use crate::flatbuffers::FlatBuffer;
use crate::flatbuffers::dtype as fbd;

/// Verifies `buffer` with the `flatbuffers` verifier, then checks that every `DType` table in it
/// describes a valid [`DType`].
pub(super) fn verify_dtype(
    buffer: &FlatBuffer,
    session: &VortexSession,
) -> VortexResult<HashMap<usize, ExtDTypeRef>> {
    let root = flatbuffers::root::<fbd::DType>(buffer)?;
    let mut verifier = DTypeVerifier {
        buffer,
        session,
        verified: HashSet::default(),
        extensions: HashMap::default(),
    };
    verifier.verify(root)?;
    Ok(verifier.extensions)
}

struct DTypeVerifier<'a> {
    buffer: &'a FlatBuffer,
    session: &'a VortexSession,
    /// Tables already verified. Equal subtrees are interned, so one table can have many parents.
    verified: HashSet<usize>,
    extensions: HashMap<usize, ExtDTypeRef>,
}

impl DTypeVerifier<'_> {
    fn verify(&mut self, dtype: fbd::DType<'_>) -> VortexResult<()> {
        if !self.verified.insert(dtype._tab.loc()) {
            return Ok(());
        }

        match dtype.type_type() {
            fb::Type::Null => {}
            fb::Type::Bool => {
                required(dtype.type__as_bool(), "bool")?;
            }
            fb::Type::Primitive => {
                let primitive = required(dtype.type__as_primitive(), "primitive")?;
                PType::try_from(primitive.ptype())?;
            }
            fb::Type::Decimal => {
                let decimal = required(dtype.type__as_decimal(), "decimal dtype")?;
                DecimalDType::try_new(decimal.precision(), decimal.scale())?;
            }
            fb::Type::Utf8 => {
                required(dtype.type__as_utf_8(), "utf-8")?;
            }
            fb::Type::Binary => {
                required(dtype.type__as_binary(), "binary")?;
            }
            fb::Type::FixedSizeBinary => {
                required(dtype.type__as_fixed_size_binary(), "fixed-size binary")?;
            }
            fb::Type::Variant => {
                required(dtype.type__as_variant(), "variant")?;
            }
            fb::Type::List => {
                let list = required(dtype.type__as_list(), "list")?;
                self.verify(required(list.element_type(), "list element type")?)?;
            }
            fb::Type::FixedSizeList => {
                let list = required(dtype.type__as_fixed_size_list(), "fixed-size list")?;
                self.verify(required(list.element_type(), "list element type")?)?;
            }
            fb::Type::Map => {
                let map = required(dtype.type__as_map(), "map")?;
                let key = required(map.key_type(), "map key type")?;
                let value = required(map.value_type(), "map value type")?;
                self.verify(key)?;
                self.verify(value)?;
                vortex_ensure!(
                    !self.parse(key)?.is_nullable(),
                    "map key dtype must be non-nullable"
                );
            }
            fb::Type::Struct_ => {
                let struct_ = required(dtype.type__as_struct_(), "struct")?;
                let names = required(struct_.names(), "struct names")?;
                let dtypes = required(struct_.dtypes(), "struct dtypes")?;
                vortex_ensure_eq!(
                    names.len(),
                    dtypes.len(),
                    "length mismatch between struct names and dtypes"
                );
                for field in dtypes.iter() {
                    self.verify(field)?;
                }
            }
            fb::Type::Union => {
                let union = required(dtype.type__as_union(), "union")?;
                let names: FieldNames = required(union.names(), "union names")?.iter().collect();
                let dtypes = required(union.dtypes(), "union dtypes")?;
                let type_ids: Vec<u8> = required(union.type_ids(), "union type_ids")?
                    .iter()
                    .map(i8::cast_unsigned)
                    .collect();
                UnionVariants::validate_shape(&names, dtypes.len(), &type_ids)?;
                for variant in dtypes.iter() {
                    self.verify(variant)?;
                }
            }
            fb::Type::Extension => {
                let ext = required(dtype.type__as_extension(), "extension")?;
                let storage = required(ext.storage_dtype(), "extension storage dtype")?;
                self.verify(storage)?;
                // Extension metadata is deserialized against the parsed storage dtype.
                let storage_dtype = self
                    .parse(storage)
                    .map_err(|e| e.with_context("failed to create DType from flatbuffer"))?;
                let id = ExtId::from(required(ext.id(), "extension id")?);
                let metadata = required(ext.metadata(), "extension metadata")?.bytes();
                let ext_dtype = if let Some(vtable) = self.session.dtypes().registry().get(&id) {
                    vtable.deserialize(metadata, storage_dtype)?
                } else if self.session.allows_unknown() {
                    ForeignExtDType::from_parts(id, metadata.to_vec(), storage_dtype)?
                } else {
                    vortex_bail!("DType extension ID {id} doesn't exist");
                };
                self.extensions.insert(dtype._tab.loc(), ext_dtype);
            }
            _ => vortex_bail!("Unknown DType variant {}", dtype.type_type().0),
        }

        Ok(())
    }

    fn parse(&self, dtype: fbd::DType<'_>) -> VortexResult<DType> {
        parse_dtype(dtype, self.buffer, Fields::Eager(&self.extensions))
    }
}

fn required<T>(value: Option<T>, what: &str) -> VortexResult<T> {
    value.ok_or_else(|| vortex_err!("failed to parse {what} from flatbuffer"))
}
