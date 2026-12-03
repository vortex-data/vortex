// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Projects retained heap bytes for [`DType`] graphs.
//!
//! Unresolved lazy fields are counted as if their dtypes were materialized, without resolving
//! them. Their backing FlatBuffers are also counted. The result is a projection, not a measurement
//! of current process memory. Sharing is deduplicated within one footprint. Allocator bookkeeping,
//! some Arc control blocks, and hidden extension allocations are omitted.

use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::OnceLock;

use flatbuffers::ForwardsUOffset;
use flatbuffers::Vector;
use vortex_utils::aliases::hash_set::HashSet;

use crate::dtype::DType;
use crate::dtype::FieldDType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::MapDType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::flatbuffers::dtype as fbd;

/// The bytes of the strong and weak reference counts at the start of every `Arc` allocation.
const ARC_HEADER_BYTES: usize = 2 * size_of::<usize>();

/// The bytes of the `Arc<OnceLock<DType>>` cell that holds the resolved dtype of a lazy field.
const LAZY_DTYPE_BYTES: usize = size_of::<OnceLock<DType>>() + ARC_HEADER_BYTES;

impl DType {
    /// Projects the heap bytes retained by this dtype after lazy fields are materialized, without
    /// resolving them.
    ///
    /// The estimate includes lazy-field backing buffers but excludes the root `DType` value. It
    /// omits allocator bookkeeping, some Arc control blocks, extension-owned heap allocations,
    /// and sharing with other roots. It is not a measurement of current process memory.
    /// FlatBuffer buffers are counted by visible length, so a slice may retain more backing memory
    /// than this estimate includes.
    pub fn projected_retained_bytes(&self) -> usize {
        DTypeFootprint::default().add(self)
    }
}

/// Tracks retained heap allocations shared across dtype roots.
///
/// Lazy fields are projected without being resolved. Sharing is deduplicated only within this
/// footprint. A separate footprint counts the same allocation again. Inline storage for the root
/// values is not included. The estimate omits allocator bookkeeping, some Arc control blocks, and
/// extension-owned heap allocations.
///
/// The tracker borrows each root for `'a`, so its shared allocations remain alive while they are
/// being counted.
#[derive(Default)]
pub struct DTypeFootprint<'a> {
    borrowed: PhantomData<&'a DType>,
    owners: HashSet<*const ()>,
    fields: HashSet<*const ()>,
    list_dtypes: HashSet<*const DType>,
    extensions: HashSet<*const ()>,
    buffers: HashSet<*const ()>,
    field_name_slices: HashSet<*const ()>,
    names: HashSet<*const ()>,
}

impl<'a> DTypeFootprint<'a> {
    /// Adds `dtype` and returns the bytes not already counted by this footprint.
    pub fn add(&mut self, dtype: &'a DType) -> usize {
        self.dtype(dtype)
    }

    fn dtype(&mut self, dtype: &'a DType) -> usize {
        match dtype {
            DType::Struct(fields, _) => self.struct_fields(fields),
            DType::Union(variants, _) => self.union_variants(variants),
            DType::List(element, _) | DType::FixedSizeList(element, ..) => {
                if self.record_list_dtype(element) {
                    size_of::<DType>().saturating_add(self.dtype(element))
                } else {
                    0
                }
            }
            DType::Map(map, _) => self.map_fields(map),
            DType::Extension(extension) => {
                if extension.record_footprint(self) {
                    extension
                        .footprint_bytes()
                        .saturating_add(self.dtype(extension.storage_dtype()))
                } else {
                    0
                }
            }
            DType::Null
            | DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
            | DType::FixedSizeBinary(..)
            | DType::Variant(_) => 0,
        }
    }

    fn struct_fields(&mut self, fields: &'a StructFields) -> usize {
        if !fields.record_footprint(self) {
            return 0;
        }

        self.named_fields(
            fields.footprint_bytes(),
            fields.names(),
            fields.raw_fields(),
        )
    }

    fn union_variants(&mut self, variants: &'a UnionVariants) -> usize {
        if !variants.record_footprint(self) {
            return 0;
        }

        self.named_fields(
            variants.footprint_bytes(),
            variants.names(),
            variants.raw_variants(),
        )
    }

    fn named_fields(
        &mut self,
        footprint_bytes: usize,
        names: &'a FieldNames,
        fields: &'a [FieldDType],
    ) -> usize {
        let mut bytes = footprint_bytes;
        if names.record_footprint(self) {
            bytes = bytes.saturating_add(names.footprint_bytes());
        }

        for name in names.iter() {
            bytes = bytes.saturating_add(self.name(name));
        }

        for field in fields {
            bytes = bytes.saturating_add(self.field(field));
        }

        bytes
    }

    /// Counts a map's shared container and its key and value fields.
    fn map_fields(&mut self, map: &'a MapDType) -> usize {
        if !map.record_footprint(self) {
            return 0;
        }

        let (key, value) = map.raw_key_value();

        map.footprint_bytes()
            .saturating_add(self.field(key))
            .saturating_add(self.field(value))
    }

    /// Counts a field's lazy cell and backing buffer, then its resolved or projected dtype.
    fn field(&mut self, field: &'a FieldDType) -> usize {
        if !field.record_footprint(self) {
            return 0;
        }

        let Some(view) = field.view() else {
            return field.parsed().map_or(0, |dtype| self.dtype(dtype));
        };

        let mut bytes = LAZY_DTYPE_BYTES;
        let buffer = view.buffer();

        // Lazy fields parsed from one FlatBuffer share it, so count the buffer once.
        if self.buffers.insert(buffer.as_ref().as_ptr().cast()) {
            bytes = bytes.saturating_add(buffer.len());
        }

        let nested = field
            .parsed()
            .map(|dtype| self.dtype(dtype))
            .unwrap_or_else(|| self.serialized_dtype(view.flatbuffer()));

        bytes.saturating_add(nested)
    }

    /// Projects a dtype encoded in a FlatBuffer without constructing it.
    fn serialized_dtype(&mut self, dtype: fbd::DType<'a>) -> usize {
        match dtype.type_type() {
            fbd::Type::Struct_ => dtype.type__as_struct_().map_or(0, |fields| {
                self.serialized_named_fields(
                    fields.names(),
                    fields.dtypes(),
                    StructFields::projected_footprint_bytes,
                )
            }),
            fbd::Type::Union => dtype.type__as_union().map_or(0, |variants| {
                self.serialized_named_fields(
                    variants.names(),
                    variants.dtypes(),
                    UnionVariants::projected_footprint_bytes,
                )
            }),
            fbd::Type::List => dtype
                .type__as_list()
                .and_then(|list| list.element_type())
                .map_or(0, |element| {
                    size_of::<DType>().saturating_add(self.serialized_dtype(element))
                }),
            fbd::Type::FixedSizeList => dtype
                .type__as_fixed_size_list()
                .and_then(|list| list.element_type())
                .map_or(0, |element| {
                    size_of::<DType>().saturating_add(self.serialized_dtype(element))
                }),
            fbd::Type::Map => dtype.type__as_map().map_or(0, |map| {
                MapDType::projected_footprint_bytes()
                    .saturating_add(LAZY_DTYPE_BYTES.saturating_mul(2))
                    .saturating_add(map.key_type().map_or(0, |key| self.serialized_dtype(key)))
                    .saturating_add(
                        map.value_type()
                            .map_or(0, |value| self.serialized_dtype(value)),
                    )
            }),
            fbd::Type::Extension => dtype.type__as_extension().map_or(0, |extension| {
                let metadata_bytes = extension.metadata().map_or(0, |metadata| metadata.len());
                size_of::<DType>()
                    .saturating_add(metadata_bytes)
                    .saturating_add(
                        extension
                            .storage_dtype()
                            .map_or(0, |storage| self.serialized_dtype(storage)),
                    )
            }),
            _ => 0,
        }
    }

    /// Projects a serialized struct or union using the estimated parsed container size.
    ///
    /// Only name and dtype pairs are included. Each child dtype is counted as an unresolved lazy
    /// field.
    fn serialized_named_fields(
        &mut self,
        names: Option<Vector<'a, ForwardsUOffset<&'a str>>>,
        dtypes: Option<Vector<'a, ForwardsUOffset<fbd::DType<'a>>>>,
        projected_footprint_bytes: fn(usize) -> usize,
    ) -> usize {
        let count = names
            .map_or(0, |names| names.len())
            .min(dtypes.map_or(0, |dtypes| dtypes.len()));

        let mut bytes = projected_footprint_bytes(count);
        for name in names.into_iter().flatten().take(count) {
            bytes = bytes.saturating_add(Self::serialized_name(name));
        }

        for child in dtypes.into_iter().flatten().take(count) {
            bytes = bytes
                .saturating_add(LAZY_DTYPE_BYTES)
                .saturating_add(self.serialized_dtype(child));
        }

        bytes
    }

    fn name(&mut self, name: &'a FieldName) -> usize {
        let identity = Arc::as_ptr(name.inner()).cast::<()>();
        if self.names.insert(identity) {
            Self::serialized_name(name.as_ref())
        } else {
            0
        }
    }

    fn serialized_name(name: &str) -> usize {
        name.len().saturating_add(ARC_HEADER_BYTES)
    }

    pub(crate) fn record_owner<T: ?Sized>(&mut self, owner: &'a Arc<T>) -> bool {
        self.owners.insert(Arc::as_ptr(owner).cast())
    }

    pub(crate) fn record_extension<T: ?Sized>(&mut self, extension: &'a Arc<T>) -> bool {
        self.extensions.insert(Arc::as_ptr(extension).cast())
    }

    pub(crate) fn record_field_names(&mut self, names: &'a Arc<[FieldName]>) -> bool {
        self.field_name_slices.insert(Arc::as_ptr(names).cast())
    }

    pub(crate) fn record_field(&mut self, field: &'a FieldDType) -> bool {
        self.fields.insert(std::ptr::from_ref(field).cast())
    }

    pub(crate) fn record_field_cell(&mut self, cell: &'a Arc<OnceLock<DType>>) -> bool {
        self.fields.insert(Arc::as_ptr(cell).cast())
    }

    fn record_list_dtype(&mut self, dtype: &'a Arc<DType>) -> bool {
        self.list_dtypes.insert(Arc::as_ptr(dtype))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_session::VortexSession;

    use crate::dtype::DType;
    use crate::dtype::DTypeFootprint;
    use crate::dtype::FieldName;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::flatbuffers::WriteFlatBufferExt;

    #[test]
    fn test_shared_dtype_dag_scales_with_owners() {
        let leaf = DType::Primitive(PType::I32, Nullability::NonNullable);
        let linear = (0..24).fold(leaf.clone(), |child, _| {
            DType::Struct(
                StructFields::from_iter([("child", child)]),
                Nullability::NonNullable,
            )
        });
        let shared = (0..24).fold(leaf, |child, _| {
            DType::Struct(
                StructFields::from_iter([("left", child.clone()), ("right", child)]),
                Nullability::NonNullable,
            )
        });

        assert!(
            shared.projected_retained_bytes()
                <= linear.projected_retained_bytes().saturating_mul(3)
        );
    }

    #[test]
    fn test_shared_dtype_allocations_are_counted_once_across_roots() {
        let shared = DType::List(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            Nullability::NonNullable,
        );
        let left = DType::struct_([("left", shared.clone())], Nullability::NonNullable);
        let right = DType::struct_([("right", shared)], Nullability::NonNullable);
        let separate_bytes = left
            .projected_retained_bytes()
            .saturating_add(right.projected_retained_bytes());

        let mut footprint = DTypeFootprint::default();
        let shared_bytes = footprint.add(&left).saturating_add(footprint.add(&right));

        assert!(shared_bytes < separate_bytes);
    }

    #[test]
    fn test_shared_field_name_slots_are_counted_once_across_struct_owners() {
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

        let mut shared_footprint = DTypeFootprint::default();
        let shared_bytes = shared_footprint
            .add(&left)
            .saturating_add(shared_footprint.add(&right));

        let separate_left = DType::Struct(
            StructFields::new(FieldNames::from([name.clone()]), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let separate_right = DType::Struct(
            StructFields::new(FieldNames::from([name]), vec![DType::Null]),
            Nullability::NonNullable,
        );
        let mut separate_footprint = DTypeFootprint::default();
        let separate_bytes = separate_footprint
            .add(&separate_left)
            .saturating_add(separate_footprint.add(&separate_right));

        assert_eq!(
            shared_bytes.saturating_add(size_of::<FieldName>()),
            separate_bytes
        );
    }

    #[test]
    fn test_projected_retained_bytes_does_not_resolve_unknown_lazy_extension() -> VortexResult<()> {
        #[expect(
            clippy::disallowed_methods,
            reason = "constructing a test extension ID"
        )]
        let id = ExtId::new("test.unknown-footprint");
        let extension = ForeignExtDType::from_parts(id, vec![1; 4096], DType::Null)?;
        let dtype = DType::Struct(
            StructFields::from_iter([("unread", DType::Extension(extension))]),
            Nullability::NonNullable,
        );
        let buffer = dtype.write_flatbuffer_bytes()?;
        let session = VortexSession::empty();
        session.allow_unknown();
        let parsed = DType::from_flatbuffer(buffer, &session)?;
        let DType::Struct(fields, _) = &parsed else {
            vortex_bail!("expected a struct dtype to parse as a struct, got {parsed}");
        };
        assert!(fields.raw_fields()[0].parsed().is_none());

        let estimate = parsed.projected_retained_bytes();

        assert!(estimate > 4096);
        assert!(fields.raw_fields()[0].parsed().is_none());
        Ok(())
    }

    #[test]
    fn test_serialized_names_are_counted_per_occurrence() -> VortexResult<()> {
        let retained_without_wire = |name: &str| -> VortexResult<usize> {
            let fields = DType::struct_([(name, DType::Null)], Nullability::NonNullable);
            let dtype = DType::struct_(
                [("left", fields.clone()), ("right", fields)],
                Nullability::NonNullable,
            );
            let bytes = dtype.write_flatbuffer_bytes()?;
            let wire_len = bytes.len();
            let dtype = DType::from_flatbuffer(bytes, &VortexSession::empty())?;
            Ok(dtype.projected_retained_bytes() - wire_len)
        };

        assert_eq!(
            retained_without_wire("longer_name")? - retained_without_wire("name")?,
            2 * ("longer_name".len() - "name".len())
        );
        Ok(())
    }
}
