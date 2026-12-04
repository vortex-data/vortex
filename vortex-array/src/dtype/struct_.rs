// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem::size_of;
use std::sync::Arc;
use std::sync::OnceLock;

use itertools::Itertools;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_utils::ProjectRetainedSize;
use vortex_utils::RetainedSize;
use vortex_utils::aliases::hash_map::HashMap;

use crate::dtype::DType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::PType;
use crate::dtype::footprint::visit_serialized_dtype;
use crate::dtype::serde::flatbuffers::ViewedDType;

/// DType of a struct's field, either owned or a pointer to an underlying flatbuffer.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct FieldDType {
    inner: FieldDTypeInner,
}

impl From<ViewedDType> for FieldDType {
    fn from(value: ViewedDType) -> Self {
        let view = FieldDTypeInner::View(value, Arc::new(OnceLock::new()));
        Self { inner: view }
    }
}

impl From<DType> for FieldDType {
    fn from(value: DType) -> Self {
        Self {
            inner: FieldDTypeInner::Owned(value),
        }
    }
}

impl From<PType> for FieldDType {
    fn from(value: PType) -> Self {
        Self {
            inner: FieldDTypeInner::Owned(DType::from(value)),
        }
    }
}

#[derive(Debug, Clone)]
enum FieldDTypeInner {
    /// Owned DType instance
    // TODO(ngates): we should consider making this an Arc<DType>.
    Owned(DType),
    /// A view over a flatbuffer, parsed on first access and cached after.
    /// We cache it because it's requested for every field for every file.
    /// If there are many files with wide schemas (think clickbench),
    /// re-parsing each field is costly
    /// Views come from [`DType::from_flatbuffer`], which verifies the whole buffer first.
    View(ViewedDType, Arc<OnceLock<DType>>),
}

impl PartialEq for FieldDTypeInner {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Owned(lhs), Self::Owned(rhs)) => lhs == rhs,
            (Self::View(left_view, left_lock), Self::View(right_view, right_lock)) => {
                let lhs = left_lock.get_or_init(|| {
                    DType::try_from(left_view.clone())
                        .vortex_expect("Failed to parse FieldDType into DType")
                });
                let rhs = right_lock.get_or_init(|| {
                    DType::try_from(right_view.clone())
                        .vortex_expect("Failed to parse FieldDType into DType")
                });

                lhs == rhs
            }
            (Self::View(view, lock), Self::Owned(owned))
            | (Self::Owned(owned), Self::View(view, lock)) => {
                let view = lock.get_or_init(|| {
                    DType::try_from(view.clone())
                        .vortex_expect("Failed to parse FieldDType into DType")
                });
                owned == view
            }
        }
    }
}
impl Eq for FieldDTypeInner {}

impl Hash for FieldDTypeInner {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            FieldDTypeInner::Owned(owned) => {
                owned.hash(state);
            }
            FieldDTypeInner::View(view, lock) => {
                let owned = lock.get_or_init(|| {
                    DType::try_from(view.clone())
                        .vortex_expect("Failed to parse FieldDType into DType")
                });
                owned.hash(state);
            }
        }
    }
}

impl FieldDType {
    /// Returns the concrete DType, parsing it from the underlying buffer if necessary.
    #[inline]
    pub fn value(&self) -> VortexResult<DType> {
        self.inner.value()
    }

    fn value_without_caching(&self) -> VortexResult<DType> {
        match &self.inner {
            FieldDTypeInner::Owned(dtype) => Ok(dtype.clone()),
            FieldDTypeInner::View(view, lock) => match lock.get() {
                Some(dtype) => Ok(dtype.clone()),
                None => DType::try_from(view.clone()),
            },
        }
    }

    /// Returns an owned or cached dtype without parsing a lazy field.
    pub(crate) fn parsed(&self) -> Option<&DType> {
        match &self.inner {
            FieldDTypeInner::Owned(dtype) => Some(dtype),
            FieldDTypeInner::View(_, lock) => lock.get(),
        }
    }
}

impl FieldDTypeInner {
    /// Returns a reference to the concrete DType, parsing and caching it if necessary.
    fn value_ref(&self) -> VortexResult<&DType> {
        match &self {
            FieldDTypeInner::Owned(owned) => Ok(owned),
            FieldDTypeInner::View(view, lock) => {
                if let Some(dtype) = lock.get() {
                    return Ok(dtype);
                }
                let parsed = DType::try_from(view.clone())?;
                Ok(lock.get_or_init(|| parsed))
            }
        }
    }

    fn value(&self) -> VortexResult<DType> {
        self.value_ref().cloned()
    }
}

impl ProjectRetainedSize for FieldDType {
    fn visit_retained<'a>(&'a self, size: &mut RetainedSize<'a>) {
        match &self.inner {
            FieldDTypeInner::Owned(dtype) => dtype.visit_retained(size),
            FieldDTypeInner::View(view, lock) => {
                size.visit_buffer(view.buffer().as_ref());
                size.visit_arc(lock, |_, size| {
                    if let Some(dtype) = self.parsed() {
                        dtype.visit_retained(size);
                    } else {
                        visit_serialized_dtype(view.flatbuffer(), size, view);
                    }
                });
            }
        }
    }
}

/// Type information for a struct column.
///
/// The `StructFields` holds all field names and field types, and provides
/// access to them by index or by name.
///
/// ## Duplicate field names
///
/// In memory, it is not an error for a `StructFields` to contain duplicate
/// field names. In that case, any name-based access to fields will resolve
/// to the first such field with a given name.
///
/// ```rust
/// # use vortex_array::dtype::{DType, Nullability, PType, StructFields};
///
/// let fields = StructFields::from_iter([
///     ("string_col", DType::Utf8(Nullability::NonNullable)),
///     ("binary_col", DType::Binary(Nullability::NonNullable)),
///     ("int_col", DType::Primitive(PType::I32, Nullability::Nullable)),
///     ("int_col", DType::Primitive(PType::I64, Nullability::Nullable)),
/// ]);
///
/// // Accessing a field by name will yield the first
/// assert_eq!(fields.field("int_col").unwrap(), DType::Primitive(PType::I32, Nullability::Nullable));
/// ```
#[allow(
    clippy::derived_hash_with_manual_eq,
    reason = "manual PartialEq adds Arc::ptr_eq fast path only"
)]
#[derive(Clone, Eq, Hash)]
pub struct StructFields(Arc<StructFieldsInner>);

impl PartialEq for StructFields {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl std::fmt::Debug for StructFields {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StructFields")
            .field("names", &self.0.names)
            .field("dtypes", &self.0.dtypes)
            .finish()
    }
}

impl Display for StructFields {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if f.alternate() {
            self.fmt_indented(f, 0)
        } else {
            write!(
                f,
                "{{{}}}",
                self.names()
                    .iter()
                    .zip(self.fields())
                    .map(|(n, dt)| format!("{n}={dt}"))
                    .join(", ")
            )
        }
    }
}

impl StructFields {
    fn fmt_indented(&self, f: &mut Formatter<'_>, depth: usize) -> std::fmt::Result {
        let indent = "  ".repeat(depth);
        let inner_indent = "  ".repeat(depth + 1);

        writeln!(f, "{{")?;
        for (i, (name, dtype)) in self.names().iter().zip(self.fields()).enumerate() {
            if i > 0 {
                writeln!(f, ",")?;
            }
            write!(f, "{inner_indent}{name}=")?;
            Self::fmt_dtype_indented(f, &dtype, depth + 1)?;
        }
        if !self.names().is_empty() {
            writeln!(f)?;
        }
        write!(f, "{indent}}}")
    }

    fn fmt_dtype_indented(f: &mut Formatter<'_>, dtype: &DType, depth: usize) -> std::fmt::Result {
        match dtype {
            DType::Struct(sf, nullability) => {
                sf.fmt_indented(f, depth)?;
                write!(f, "{nullability}")
            }
            DType::List(inner, nullability) => {
                write!(f, "list(")?;
                Self::fmt_dtype_indented(f, inner, depth)?;
                write!(f, "){nullability}")
            }
            DType::FixedSizeList(inner, size, nullability) => {
                write!(f, "fixed_size_list(")?;
                Self::fmt_dtype_indented(f, inner, depth)?;
                write!(f, ")[{size}]{nullability}")
            }
            _ => write!(f, "{dtype}"),
        }
    }
}

#[derive(Default)]
struct StructFieldsInner {
    names: FieldNames,
    dtypes: Arc<[FieldDType]>,
    // Derived from names, maps from field name to first index.
    indices: OnceLock<HashMap<FieldName, usize>>,
}

impl StructFieldsInner {
    fn from_fields(names: FieldNames, dtypes: Arc<[FieldDType]>) -> Self {
        Self {
            names,
            dtypes,
            indices: OnceLock::new(),
        }
    }

    fn indices(&self) -> &HashMap<FieldName, usize> {
        self.indices.get_or_init(|| {
            let mut map = HashMap::with_capacity(self.names.len());
            for (idx, name) in self.names.iter().enumerate() {
                map.entry(name.clone()).or_insert(idx);
            }
            map
        })
    }
}

impl ProjectRetainedSize for StructFields {
    fn visit_retained<'a>(&'a self, size: &mut RetainedSize<'a>) {
        size.visit_arc(&self.0, |inner, size| {
            inner.names.visit_retained(size);
            size.visit_arc(&inner.dtypes, |dtypes, size| {
                for dtype in dtypes {
                    dtype.visit_retained(size);
                }
            });

            let index_capacity = inner.indices.get().map_or(inner.dtypes.len(), |indices| {
                inner.dtypes.len().max(indices.capacity())
            });
            size.add_bytes(index_capacity.saturating_mul(size_of::<(FieldName, usize)>()));
        });
    }
}

impl PartialEq for StructFieldsInner {
    fn eq(&self, other: &Self) -> bool {
        self.names == other.names && self.dtypes == other.dtypes
    }
}

impl Eq for StructFieldsInner {}

impl Hash for StructFieldsInner {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.names.hash(state);
        self.dtypes.hash(state);
    }
}

impl StructFields {
    /// Check if these struct fields are equal, ignoring field dtype nullability recursively.
    pub fn eq_ignore_nullability(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.names == other.0.names
                && self
                    .fields()
                    .zip_eq(other.fields())
                    .all(|(lhs, rhs)| lhs.eq_ignore_nullability(&rhs)))
    }

    /// Hash these struct fields using the same equivalence relation as
    /// [`Self::eq_ignore_nullability`].
    pub(crate) fn hash_ignore_nullability<H: Hasher>(&self, state: &mut H) {
        self.0.names.hash(state);
        for field in self.fields() {
            field.hash_ignore_nullability(state);
        }
    }
}

impl Default for StructFields {
    fn default() -> Self {
        Self::empty()
    }
}

impl StructFields {
    /// The fields of the empty struct.
    pub fn empty() -> Self {
        Self(Arc::new(StructFieldsInner {
            names: FieldNames::default(),
            dtypes: Arc::from([]),
            indices: OnceLock::new(),
        }))
    }

    /// Create a new [`StructFields`] from a list of names and dtypes.
    ///
    /// # Panics
    ///
    /// Panics if `names` and `dtypes` do not have the same length. Use [`Self::try_new`] for
    /// untrusted input.
    pub fn new(names: FieldNames, dtypes: Vec<DType>) -> Self {
        Self::try_new(names, dtypes).vortex_expect("invalid struct fields")
    }

    /// Create a new [`StructFields`] from a list of names and dtypes.
    ///
    /// # Errors
    ///
    /// Returns an error if `names` and `dtypes` do not have the same length.
    pub fn try_new(names: FieldNames, dtypes: Vec<DType>) -> VortexResult<Self> {
        vortex_ensure_eq!(names.len(), dtypes.len());

        let dtypes = dtypes
            .into_iter()
            .map(|dt| FieldDType {
                inner: FieldDTypeInner::Owned(dt),
            })
            .collect::<Vec<_>>();

        Ok(Self::from_fields(names, dtypes))
    }

    /// Create a new [`StructFields`] from a  list of names and [`FieldDType`] which can be either lazily or eagerly serialized.
    pub fn from_fields(names: FieldNames, dtypes: Vec<FieldDType>) -> Self {
        if names.len() != dtypes.len() {
            vortex_panic!(
                "length mismatch between names ({}) and dtypes ({})",
                names.len(),
                dtypes.len()
            );
        }
        Self(Arc::new(StructFieldsInner::from_fields(
            names,
            dtypes.into(),
        )))
    }

    /// Returns projected bytes for a struct-field owner with this many fields.
    pub(crate) fn projected_bytes_for_fields(field_count: usize) -> usize {
        size_of::<StructFieldsInner>()
            .saturating_add(field_count.saturating_mul(size_of::<FieldDType>()))
            .saturating_add(field_count.saturating_mul(size_of::<FieldName>()))
            .saturating_add(field_count.saturating_mul(size_of::<(FieldName, usize)>()))
    }

    /// Get the names of the fields in the struct
    pub fn names(&self) -> &FieldNames {
        &self.0.names
    }

    /// Returns the number of fields in the struct
    pub fn nfields(&self) -> usize {
        self.0.names.len()
    }

    /// Returns the name of the field at the given index
    pub fn field_name(&self, index: usize) -> Option<&FieldName> {
        self.0.names.get(index)
    }

    /// Find the index of a field by name
    /// Returns `None` if the field is not found
    pub fn find(&self, name: impl AsRef<str>) -> Option<usize> {
        self.0.indices().get(name.as_ref()).copied()
    }

    /// Get the [`DType`] of a field.
    ///
    /// It is possible for there to be more than one field with
    /// the same name, in which case, this will return the DType
    /// of the first field encountered with a given name.
    pub fn field(&self, name: impl AsRef<str>) -> Option<DType> {
        let index = self.find(name)?;
        Some(
            self.0.dtypes[index]
                .value()
                .vortex_expect("field DType must be valid"),
        )
    }

    /// Get the [`DType`] of a field by index.
    pub fn field_by_index(&self, index: usize) -> Option<DType> {
        Some(
            self.0
                .dtypes
                .get(index)?
                .value()
                .vortex_expect("field DType must be valid"),
        )
    }

    /// Get a field dtype by index without populating its lazy cache.
    pub fn field_by_index_without_caching(&self, index: usize) -> Option<DType> {
        Some(
            self.0
                .dtypes
                .get(index)?
                .value_without_caching()
                .vortex_expect("field DType must be valid"),
        )
    }

    /// Returns an ordered iterator over the fields.
    pub fn fields(&self) -> impl ExactSizeIterator<Item = DType> + '_ {
        self.0
            .dtypes
            .iter()
            .map(|dt| dt.value().vortex_expect("field DType must be valid"))
    }

    /// Returns an ordered iterator over the fields, or an error if a field [`DType`] can't be decoded.
    pub fn try_fields(&self) -> VortexResult<impl ExactSizeIterator<Item = DType>> {
        let fields: Vec<DType> = self.0.dtypes.iter().map(FieldDType::value).try_collect()?;
        Ok(fields.into_iter())
    }

    /// Returns an ordered iterator over references to the field dtypes.
    ///
    /// Unlike [`Self::fields`], this does not clone each [`DType`].
    pub fn field_dtypes(&self) -> impl ExactSizeIterator<Item = &DType> + '_ {
        self.0.dtypes.iter().map(|dt| {
            dt.inner
                .value_ref()
                .vortex_expect("field DType must be valid")
        })
    }

    /// Project a subset of fields from the struct
    ///
    /// If any of the fields are not found, this method will return
    /// an error.
    pub fn project(&self, projection: &[FieldName]) -> VortexResult<Self> {
        let mut names = Vec::with_capacity(projection.len());
        let mut dtypes = Vec::with_capacity(projection.len());

        for field in projection {
            let idx = self
                .find(field)
                .ok_or_else(|| vortex_err!("{field} not found"))?;
            names.push(self.0.names[idx].clone());
            dtypes.push(self.0.dtypes[idx].clone());
        }

        Ok(StructFields::from_fields(names.into(), dtypes))
    }

    /// Returns a new [`StructFields`] without the field at the given index.
    ///
    /// ## Errors
    /// Returns an error if the index is out of bounds for the struct fields.
    pub fn without_field(&self, index: usize) -> VortexResult<Self> {
        if index >= self.nfields() {
            vortex_bail!(
                "index {} out of bounds for struct with {} fields",
                index,
                self.nfields()
            );
        }

        let names = self
            .0
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != index)
            .map(|(_, name)| name.clone())
            .collect::<FieldNames>();

        let dtypes = self
            .0
            .dtypes
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != index)
            .map(|(_, dtype)| dtype.clone())
            .collect::<Vec<_>>();

        Ok(StructFields::from_fields(names, dtypes))
    }

    /// Merge two [`StructFields`] instances into a new one.
    /// Order of fields in arguments is preserved
    ///
    /// # Errors
    /// Returns an error if the merged struct would have duplicate field names.
    pub fn disjoint_merge(&self, other: &Self) -> VortexResult<Self> {
        let names = self
            .0
            .names
            .iter()
            .chain(other.0.names.iter())
            .cloned()
            .collect::<FieldNames>();

        if !names.iter().all_unique() {
            vortex_bail!("Can't merge struct fields with duplicate names");
        }

        let dtypes = self
            .0
            .dtypes
            .iter()
            .chain(other.0.dtypes.iter())
            .cloned()
            .collect::<Vec<_>>();

        Ok(Self::from_fields(names, dtypes))
    }
}

impl<T, V> FromIterator<(T, V)> for StructFields
where
    T: Into<FieldName>,
    V: Into<FieldDType>,
{
    fn from_iter<I: IntoIterator<Item = (T, V)>>(iter: I) -> Self {
        let (names, dtypes): (Vec<_>, Vec<_>) = iter
            .into_iter()
            .map(|(name, dtype)| (name.into(), dtype.into()))
            .unzip();
        StructFields::from_fields(names.into(), dtypes)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use insta::assert_snapshot;
    use itertools::Itertools;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_session::VortexSession;

    use super::FieldDTypeInner;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::dtype::extension::ExtId;
    use crate::dtype::extension::ForeignExtDType;
    use crate::dtype::test::SESSION;
    use crate::flatbuffers::FlatBuffer;
    use crate::flatbuffers::WriteFlatBufferExt;

    #[test]
    fn nullability() {
        assert!(
            !DType::Struct(
                StructFields::new(FieldNames::default(), Vec::new()),
                Nullability::NonNullable
            )
            .is_nullable()
        );

        let primitive = DType::Primitive(PType::U8, Nullability::Nullable);
        assert!(primitive.is_nullable());
        assert!(!primitive.as_nonnullable().is_nullable());
        assert!(primitive.as_nonnullable().as_nullable().is_nullable());
    }

    #[test]
    fn test_struct() {
        let a_type = DType::Primitive(PType::I32, Nullability::Nullable);
        let b_type = DType::Bool(Nullability::NonNullable);

        let dtype = DType::Struct(
            StructFields::from_iter([("A", a_type.clone()), ("B", b_type.clone())]),
            Nullability::Nullable,
        );
        assert!(dtype.is_nullable());
        assert!(dtype.as_struct_fields_opt().is_some());
        assert!(a_type.as_struct_fields_opt().is_none());

        let sdt = dtype.as_struct_fields_opt().unwrap();
        assert_eq!(sdt.names().len(), 2);
        assert_eq!(sdt.fields().len(), 2);
        assert_eq!(sdt.names(), ["A", "B"]);
        assert_eq!(sdt.field_by_index(0).unwrap(), a_type);
        assert_eq!(sdt.field_by_index(1).unwrap(), b_type);

        let proj = sdt.project(&["B".into(), "A".into()]).unwrap();
        assert_eq!(proj.names(), ["B", "A"]);
        assert_eq!(proj.field_by_index(0).unwrap(), b_type);
        assert_eq!(proj.field_by_index(1).unwrap(), a_type);

        assert_eq!(sdt.find("A").unwrap(), 0);
        assert_eq!(sdt.find("B").unwrap(), 1);
        assert!(sdt.find("C").is_none());

        let without_a = sdt.without_field(0).unwrap();
        assert_eq!(without_a.names(), ["B"]);
        assert_eq!(without_a.field_by_index(0).unwrap(), b_type);
        assert_eq!(without_a.nfields(), 1);
    }

    #[test]
    fn test_without_field_out_of_bounds() {
        let a_type = DType::Primitive(PType::I32, Nullability::Nullable);
        let b_type = DType::Bool(Nullability::NonNullable);
        let sdt = StructFields::from_iter([("A", a_type), ("B", b_type)]);

        let result = sdt.without_field(2);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("out of bounds"));

        let result = sdt.without_field(100);
        assert!(result.is_err());
    }

    #[test]
    fn field_dtype_cache() -> VortexResult<()> {
        let inner = DType::Struct(
            StructFields::from_iter([("x", DType::Bool(Nullability::NonNullable))]),
            Nullability::NonNullable,
        );
        let dtype = DType::Struct(
            StructFields::from_iter([("a", inner)]),
            Nullability::NonNullable,
        );
        let buffer = FlatBuffer::from(dtype.write_flatbuffer_bytes()?);
        let parsed = DType::from_flatbuffer(buffer, &SESSION)?;
        let fields = parsed.as_struct_fields_opt().unwrap();

        let field = &fields.0.dtypes[0];
        let FieldDTypeInner::View(_, cell) = &field.inner else {
            panic!("flatbuffer-backed field must be a View");
        };
        assert!(cell.get().is_none());

        let first = field.value()?;
        assert!(cell.get().is_some());
        let second = field.value()?;
        let (DType::Struct(first, _), DType::Struct(second, _)) = (&first, &second) else {
            panic!("field must parse to a struct");
        };
        assert!(Arc::ptr_eq(&first.0, &second.0));
        Ok(())
    }

    #[test]
    fn test_foreign_extension_projection_preserves_lazy_metadata() -> VortexResult<()> {
        #[expect(
            clippy::disallowed_methods,
            reason = "constructing a test extension ID"
        )]
        let id = ExtId::new("test.unknown-retained-size");
        let extension = ForeignExtDType::from_parts(id, vec![1; 4096], DType::Null)?;
        let expected_field_dtype = DType::Extension(extension);
        let dtype = DType::struct_(
            [("unread", expected_field_dtype.clone())],
            Nullability::NonNullable,
        );
        let buffer = dtype.write_flatbuffer_bytes()?;
        let session = VortexSession::empty();
        session.allow_unknown();
        let parsed = DType::from_flatbuffer(buffer, &session)?;
        let DType::Struct(fields, _) = &parsed else {
            vortex_bail!("expected a struct dtype to parse as a struct, got {parsed}");
        };
        let field = &fields.0.dtypes[0];
        assert!(field.parsed().is_none());
        assert_eq!(
            fields.field_by_index_without_caching(0),
            Some(expected_field_dtype.clone())
        );
        assert!(field.parsed().is_none());

        let lazy_estimate = parsed.projected_retained_bytes();

        assert!(field.parsed().is_none());
        assert!(lazy_estimate > 4096);

        let _resolved = fields
            .field_by_index(0)
            .vortex_expect("foreign extension field must deserialize");
        assert!(field.parsed().is_some());
        assert_eq!(
            fields.field_by_index_without_caching(0),
            Some(expected_field_dtype)
        );
        assert_eq!(lazy_estimate, parsed.projected_retained_bytes());
        Ok(())
    }

    #[test]
    fn test_foreign_extension_metadata_bytes_are_projected() -> VortexResult<()> {
        #[expect(
            clippy::disallowed_methods,
            reason = "constructing a test extension ID"
        )]
        let id = ExtId::new("test.foreign-retained-size");
        let with_metadata =
            DType::Extension(ForeignExtDType::from_parts(id, vec![1; 4096], DType::Null)?);
        let without_metadata =
            DType::Extension(ForeignExtDType::from_parts(id, Vec::new(), DType::Null)?);

        assert_eq!(
            with_metadata.projected_retained_bytes() - without_metadata.projected_retained_bytes(),
            4096
        );
        Ok(())
    }

    #[test]
    fn test_merge() {
        let child_a = DType::Primitive(PType::I32, Nullability::NonNullable);
        let child_b = DType::Bool(Nullability::Nullable);
        let child_c = DType::Utf8(Nullability::NonNullable);

        let sf1 = StructFields::from_iter([("A", child_a.clone()), ("B", child_b.clone())]);

        let sf2 = StructFields::from_iter([("C", child_c.clone())]);

        let merged = StructFields::disjoint_merge(&sf1, &sf2).unwrap();
        assert_eq!(merged.names(), ["A", "B", "C"]);
        assert_eq!(
            merged.fields().collect_vec(),
            vec![child_a, child_b, child_c]
        );

        let err = StructFields::disjoint_merge(&sf1, &sf1).err().unwrap();
        assert!(err.to_string().contains("duplicate names"),);
    }

    #[test]
    fn test_display() {
        let fields = StructFields::from_iter([
            ("name", DType::Utf8(Nullability::NonNullable)),
            ("age", DType::Primitive(PType::I32, Nullability::Nullable)),
            ("active", DType::Bool(Nullability::NonNullable)),
        ]);

        assert_eq!(fields.to_string(), "{name=utf8, age=i32?, active=bool}");

        // Test empty struct
        let empty = StructFields::empty();
        assert_eq!(empty.to_string(), "{}");

        // Test nested struct
        let nested = StructFields::from_iter([
            ("id", DType::Primitive(PType::U64, Nullability::NonNullable)),
            ("data", DType::Struct(fields, Nullability::Nullable)),
        ]);
        assert_snapshot!(
            nested.to_string(),
            @"{id=u64, data={name=utf8, age=i32?, active=bool}?}"
        );
    }

    #[test]
    fn test_display_alternate() {
        let city = DType::Struct(
            StructFields::from_iter([
                ("name", DType::Utf8(Nullability::NonNullable)),
                ("id", DType::Primitive(PType::U32, Nullability::Nullable)),
            ]),
            Nullability::NonNullable,
        );

        let address = DType::Struct(
            StructFields::from_iter([
                ("street", DType::Utf8(Nullability::NonNullable)),
                ("city", city),
            ]),
            Nullability::Nullable,
        );

        let list = DType::List(Arc::new(address.clone()), Nullability::NonNullable);

        let fields = StructFields::from_iter([
            ("name", DType::Utf8(Nullability::NonNullable)),
            ("age", DType::Primitive(PType::I32, Nullability::Nullable)),
            ("address", address),
            ("past_addresses", list),
        ]);

        assert_snapshot!(format!("{fields:#}"), @"
        {
          name=utf8,
          age=i32?,
          address={
            street=utf8,
            city={
              name=utf8,
              id=u32?
            }
          }?,
          past_addresses=list({
            street=utf8,
            city={
              name=utf8,
              id=u32?
            }
          }?)
        }
        ");
    }
}
