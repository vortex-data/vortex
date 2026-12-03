// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Projects heap-owned bytes retained by dtype graphs.

use std::mem::size_of;
use std::sync::OnceLock;

use flatbuffers::ForwardsUOffset;
use flatbuffers::Vector;
use vortex_utils::ProjectRetainedSize;
use vortex_utils::RetainedSize;

use crate::dtype::DType;
use crate::dtype::MapDType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ForeignExtDType;
use crate::dtype::serde::flatbuffers::ViewedDType;
use crate::flatbuffers::dtype as fbd;

impl DType {
    /// Projects heap-owned bytes retained by this dtype without resolving lazy fields.
    ///
    /// Excludes the root's inline bytes. Lazy extensions use plugin size hints, while unregistered IDs
    /// use the foreign wrapper and metadata length. Plugin metadata heap and buffer capacity are
    /// omitted. The session's current plugin registry and initialized struct-index capacity apply.
    pub fn projected_retained_bytes(&self) -> usize {
        let mut size = RetainedSize::new();
        self.visit_retained(&mut size);
        size.total_bytes()
    }
}

impl ProjectRetainedSize for DType {
    fn visit_retained<'a>(&'a self, size: &mut RetainedSize<'a>) {
        match self {
            Self::List(element, _) | Self::FixedSizeList(element, ..) => {
                size.visit_arc(element, |element, size| element.visit_retained(size));
            }
            Self::Map(map, _) => map.visit_retained(size),
            Self::Struct(fields, _) => fields.visit_retained(size),
            Self::Union(variants, _) => variants.visit_retained(size),
            Self::Extension(extension) => extension.visit_retained(size),
            Self::Null
            | Self::Bool(_)
            | Self::Primitive(..)
            | Self::Decimal(..)
            | Self::Utf8(_)
            | Self::Binary(_)
            | Self::FixedSizeBinary(..)
            | Self::Variant(_) => {}
        }
    }
}

/// Projects a verified serialized dtype without resolving it.
pub(crate) fn visit_serialized_dtype<'a>(
    dtype: fbd::DType<'a>,
    size: &mut RetainedSize<'a>,
    view: &ViewedDType,
) {
    match dtype.type_type() {
        fbd::Type::Struct_ => {
            if let Some(fields) = dtype.type__as_struct_() {
                visit_serialized_named_fields(
                    fields.names(),
                    fields.dtypes(),
                    StructFields::projected_bytes_for_fields,
                    size,
                    view,
                );
            }
        }
        fbd::Type::Union => {
            if let Some(variants) = dtype.type__as_union() {
                visit_serialized_named_fields(
                    variants.names(),
                    variants.dtypes(),
                    UnionVariants::projected_bytes_for_variants,
                    size,
                    view,
                );
            }
        }
        fbd::Type::List => {
            if let Some(element) = dtype.type__as_list().and_then(|list| list.element_type()) {
                size.add_bytes(size_of::<DType>());
                visit_serialized_dtype(element, size, view);
            }
        }
        fbd::Type::FixedSizeList => {
            if let Some(element) = dtype
                .type__as_fixed_size_list()
                .and_then(|list| list.element_type())
            {
                size.add_bytes(size_of::<DType>());
                visit_serialized_dtype(element, size, view);
            }
        }
        fbd::Type::Map => {
            if let Some(map) = dtype.type__as_map() {
                size.add_bytes(MapDType::projected_bytes());
                size.add_bytes(size_of::<OnceLock<DType>>().saturating_mul(2));
                if let Some(key) = map.key_type() {
                    visit_serialized_dtype(key, size, view);
                }
                if let Some(value) = map.value_type() {
                    visit_serialized_dtype(value, size, view);
                }
            }
        }
        fbd::Type::Extension => {
            if let Some(extension) = dtype.type__as_extension() {
                if let Some(id) = extension.id() {
                    if let Some(plugin) = view.extension_plugin(id) {
                        if let Some(payload_size) = plugin.projected_payload_size() {
                            size.add_bytes(payload_size);
                        }
                    } else {
                        size.add_bytes(size_of::<ExtDType<ForeignExtDType>>());
                        if let Some(metadata) = extension.metadata() {
                            size.add_bytes(metadata.len());
                        }
                    }
                }
                if let Some(storage) = extension.storage_dtype() {
                    visit_serialized_dtype(storage, size, view);
                }
            }
        }
        fbd::Type::Null
        | fbd::Type::Bool
        | fbd::Type::Primitive
        | fbd::Type::Decimal
        | fbd::Type::Utf8
        | fbd::Type::Binary
        | fbd::Type::FixedSizeBinary
        | fbd::Type::Variant
        | fbd::Type::NONE => {}
        _ => unreachable!(
            "DTypeVerifier rejects unknown dtype tags before visiting serialized tables."
        ),
    }
}

fn visit_serialized_named_fields<'a>(
    names: Option<Vector<'a, ForwardsUOffset<&'a str>>>,
    dtypes: Option<Vector<'a, ForwardsUOffset<fbd::DType<'a>>>>,
    projected_bytes: fn(usize) -> usize,
    size: &mut RetainedSize<'a>,
    view: &ViewedDType,
) {
    let count = names
        .map_or(0, |names| names.len())
        .min(dtypes.map_or(0, |dtypes| dtypes.len()));

    size.add_bytes(projected_bytes(count));
    for name in names.into_iter().flatten().take(count) {
        size.add_bytes(name.len());
    }
    for dtype in dtypes.into_iter().flatten().take(count) {
        size.add_bytes(size_of::<OnceLock<DType>>());
        visit_serialized_dtype(dtype, size, view);
    }
}

#[cfg(test)]
mod tests {
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::ProjectRetainedSize;
    use super::RetainedSize;
    use crate::dtype::DType;
    use crate::dtype::FieldName;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::StructFields;
    use crate::flatbuffers::WriteFlatBufferExt;

    #[test]
    fn test_shared_field_names_are_counted_once_across_struct_owners() {
        let name = FieldName::from("field");
        let shared_names = FieldNames::from([name.clone()]);
        let left = DType::Struct(
            StructFields::new(shared_names.clone(), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let right = DType::Struct(
            StructFields::new(shared_names, vec![DType::Null]),
            Nullability::NonNullable,
        );
        let mut shared_size = RetainedSize::new();
        left.visit_retained(&mut shared_size);
        right.visit_retained(&mut shared_size);

        let separate_left = DType::Struct(
            StructFields::new(FieldNames::from([name.clone()]), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let separate_right = DType::Struct(
            StructFields::new(FieldNames::from([name]), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let mut separate_size = RetainedSize::new();
        separate_left.visit_retained(&mut separate_size);
        separate_right.visit_retained(&mut separate_size);

        assert_eq!(
            shared_size.total_bytes() + size_of::<FieldName>(),
            separate_size.total_bytes()
        );
    }

    #[test]
    fn test_lazy_fields_sharing_a_buffer_are_each_projected() -> VortexResult<()> {
        let retained_without_wire = |name: &str| -> VortexResult<usize> {
            let child = DType::struct_([(name, DType::Null)], Nullability::NonNullable);
            let dtype = DType::struct_(
                [("left", child.clone()), ("right", child)],
                Nullability::NonNullable,
            );
            let buffer = dtype.write_flatbuffer_bytes()?;
            let wire_bytes = buffer.len();
            let dtype = DType::from_flatbuffer(buffer, &VortexSession::empty())?;

            Ok(dtype.projected_retained_bytes() - wire_bytes)
        };

        assert_eq!(
            retained_without_wire("longer_name")? - retained_without_wire("name")?,
            2 * ("longer_name".len() - "name".len())
        );
        Ok(())
    }
}
