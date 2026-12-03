// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Projects heap-owned bytes retained by dtype graphs.
//!
//! This module routes dtype variants and reads lazy child types from verified FlatBuffer views.
//! Each owner type accounts for its allocations through [ProjectRetainedSize].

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
use crate::flatbuffers::dtype as fbd;

impl DType {
    /// Projects heap-owned bytes retained by this dtype without resolving lazy fields.
    ///
    /// This excludes the inline bytes of this root dtype. FlatBuffer bytes use visible slice
    /// lengths, not backing allocation capacity.
    ///
    /// A lazy extension field adds its serialized metadata length. After resolution, that
    /// contribution is replaced by the erased Arc payload, which includes inline extension
    /// metadata and storage dtype. The storage dtype's reachable allocations are visited too.
    /// [`ExtDTypePlugin`](crate::dtype::extension::ExtDTypePlugin) has no retained-size hook for
    /// heap allocations owned by extension metadata. The estimate reflects the current resolution
    /// state and can change when a field resolves.
    ///
    /// A struct field lookup creates a cached name index. Before lookup, this method estimates one
    /// entry per field. After lookup, it uses the allocated capacity, so the estimate can change.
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

/// Adds projected heap bytes for a serialized dtype without materializing its children.
pub(crate) fn visit_serialized_dtype<'a>(dtype: fbd::DType<'a>, size: &mut RetainedSize<'a>) {
    match dtype.type_type() {
        fbd::Type::Struct_ => {
            if let Some(fields) = dtype.type__as_struct_() {
                visit_serialized_named_fields(
                    fields.names(),
                    fields.dtypes(),
                    StructFields::projected_bytes_for_fields,
                    size,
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
                );
            }
        }
        fbd::Type::List => {
            if let Some(element) = dtype.type__as_list().and_then(|list| list.element_type()) {
                size.add_bytes(size_of::<DType>());
                visit_serialized_dtype(element, size);
            }
        }
        fbd::Type::FixedSizeList => {
            if let Some(element) = dtype
                .type__as_fixed_size_list()
                .and_then(|list| list.element_type())
            {
                size.add_bytes(size_of::<DType>());
                visit_serialized_dtype(element, size);
            }
        }
        fbd::Type::Map => {
            if let Some(map) = dtype.type__as_map() {
                size.add_bytes(MapDType::projected_bytes());
                size.add_bytes(size_of::<OnceLock<DType>>().saturating_mul(2));
                if let Some(key) = map.key_type() {
                    visit_serialized_dtype(key, size);
                }
                if let Some(value) = map.value_type() {
                    visit_serialized_dtype(value, size);
                }
            }
        }
        fbd::Type::Extension => {
            if let Some(extension) = dtype.type__as_extension() {
                if let Some(metadata) = extension.metadata() {
                    size.add_bytes(metadata.len());
                }
                if let Some(storage) = extension.storage_dtype() {
                    visit_serialized_dtype(storage, size);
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

/// Adds projected storage for serialized field names and types that appear in both vectors.
fn visit_serialized_named_fields<'a>(
    names: Option<Vector<'a, ForwardsUOffset<&'a str>>>,
    dtypes: Option<Vector<'a, ForwardsUOffset<fbd::DType<'a>>>>,
    projected_bytes: fn(usize) -> usize,
    size: &mut RetainedSize<'a>,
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
        visit_serialized_dtype(dtype, size);
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::sync::Arc;

    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::ProjectRetainedSize;
    use super::RetainedSize;
    use crate::dtype::DType;
    use crate::dtype::FieldName;
    use crate::dtype::FieldNames;
    use crate::dtype::MapDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::UnionVariants;
    use crate::flatbuffers::WriteFlatBufferExt;

    #[test]
    fn test_list_payload_excludes_the_root_dtype() {
        let dtype = DType::List(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            Nullability::NonNullable,
        );

        assert_eq!(dtype.projected_retained_bytes(), size_of::<DType>());
    }

    #[test]
    fn test_shared_and_distinct_equal_arc_dtype_owners_use_identity() {
        let child = DType::Primitive(PType::I32, Nullability::NonNullable);
        let shared = Arc::new(child.clone());
        let left = DType::List(Arc::clone(&shared), Nullability::NonNullable);
        let right = DType::List(Arc::clone(&shared), Nullability::NonNullable);

        let mut shared_size = RetainedSize::new();
        left.visit_retained(&mut shared_size);
        right.visit_retained(&mut shared_size);

        let distinct_left = DType::List(Arc::new(child.clone()), Nullability::NonNullable);
        let distinct_right = DType::List(Arc::new(child), Nullability::NonNullable);
        assert_eq!(distinct_left, distinct_right);
        let mut distinct_size = RetainedSize::new();
        distinct_left.visit_retained(&mut distinct_size);
        distinct_right.visit_retained(&mut distinct_size);

        assert_eq!(shared_size.total_bytes(), size_of::<DType>());
        assert_eq!(distinct_size.total_bytes(), 2 * size_of::<DType>());
    }

    #[test]
    fn test_shared_struct_fields_owner_is_counted_once() {
        let names = FieldNames::from([FieldName::from("field")]);
        let fields = StructFields::new(names.clone(), vec![DType::Null]);
        let left = DType::Struct(fields.clone(), Nullability::NonNullable);
        let right = DType::Struct(fields, Nullability::NonNullable);

        let mut shared_size = RetainedSize::new();
        left.visit_retained(&mut shared_size);
        right.visit_retained(&mut shared_size);

        let distinct_left = DType::Struct(
            StructFields::new(names.clone(), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let distinct_right = DType::Struct(
            StructFields::new(names, vec![DType::Null]),
            Nullability::NonNullable,
        );
        assert_eq!(distinct_left, distinct_right);
        let mut distinct_size = RetainedSize::new();
        distinct_left.visit_retained(&mut distinct_size);
        distinct_right.visit_retained(&mut distinct_size);

        assert!(distinct_size.total_bytes() > shared_size.total_bytes());
    }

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
    fn test_map_and_union_owner_visits_deduplicate_clones() -> VortexResult<()> {
        let map = MapDType::try_new(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            false,
        )?;
        let map_root = DType::Map(map, Nullability::NonNullable);
        let mut map_size = RetainedSize::new();
        map_root.visit_retained(&mut map_size);
        let map_root_clone = map_root.clone();
        map_root_clone.visit_retained(&mut map_size);
        assert_eq!(map_size.total_bytes(), map_root.projected_retained_bytes());

        let variants = UnionVariants::new(
            ["integer", "string"].into(),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::Nullable),
            ],
        )?;
        let union_root = DType::Union(variants, Nullability::NonNullable);
        let mut union_size = RetainedSize::new();
        union_root.visit_retained(&mut union_size);
        let union_root_clone = union_root.clone();
        union_root_clone.visit_retained(&mut union_size);
        assert_eq!(
            union_size.total_bytes(),
            union_root.projected_retained_bytes()
        );

        Ok(())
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
