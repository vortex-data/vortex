// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use DType::*;
use itertools::Itertools;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;

use super::DType;
use crate::dtype::FieldDType;
use crate::dtype::FieldName;
use crate::dtype::MapDType;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::UnionVariants;
use crate::dtype::decimal::DecimalDType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::nullability::Nullability;

/// This trait is implemented by native Rust types that can be converted
/// to and from Vortex scalar values.
/// e.g. `&str` -> `DType::Utf8`
///      `bool` -> `DType::Bool`
///
/// The dtype is the one closet matching the domain of the rust type
/// e.g. `Option<T>` -> Nullable DType.
pub trait NativeDType {
    /// Returns the Vortex data type for this scalar type.
    fn dtype() -> DType;
}

/// Assert that the size of DType is 24 bytes.
#[cfg(not(target_arch = "wasm32"))]
const _: [(); size_of::<DType>()] = [(); 24]; // FIXME(ngates): should we keep this at 16?

/// Assert that the size of DType is 12 bytes on wasm32.
#[cfg(target_arch = "wasm32")]
const _: [(); size_of::<DType>()] = [(); 12];

impl DType {
    /// The default `DType` for bytes.
    pub const BYTES: Self = Primitive(PType::U8, Nullability::NonNullable);

    /// Get the nullability of the `DType`.
    #[inline]
    pub fn nullability(&self) -> Nullability {
        self.is_nullable().into()
    }

    /// Check if the `DType` is [`Nullability::Nullable`].
    #[inline]
    pub fn is_nullable(&self) -> bool {
        match self {
            Null => true,
            Bool(null)
            | Primitive(_, null)
            | Decimal(_, null)
            | Utf8(null)
            | Binary(null)
            | FixedSizeBinary(_, null)
            | List(_, null)
            | FixedSizeList(_, _, null)
            | Map(_, null)
            | Struct(_, null)
            | Union(_, null)
            | Variant(null) => matches!(null, Nullability::Nullable),
            Extension(ext_dtype) => ext_dtype.storage_dtype().is_nullable(),
        }
    }

    /// Whether the dtype is already non-nullable or can be narrowed at the top level.
    pub(crate) fn has_non_nullable_form(&self) -> bool {
        match self {
            Null => false,
            Extension(ext) => ext.has_non_nullable_form(),
            _ => true,
        }
    }

    /// Returns the non-nullable form of this dtype, or `None` if it cannot become non-nullable.
    ///
    /// An already non-nullable dtype is returned unchanged. An opaque extension read without
    /// its owning plugin cannot be narrowed.
    pub fn try_as_nonnullable(&self) -> Option<Self> {
        self.has_non_nullable_form().then(|| self.as_nonnullable())
    }

    /// Returns this dtype with non-nullable outer nullability.
    ///
    /// # Panics
    ///
    /// Panics if the dtype cannot be narrowed. Use [`Self::try_as_nonnullable`] to check.
    pub fn as_nonnullable(&self) -> Self {
        self.with_nullability(Nullability::NonNullable)
    }

    /// Get a new `DType` with [`Nullability::Nullable`] (but otherwise the same as `self`)
    pub fn as_nullable(&self) -> Self {
        self.with_nullability(Nullability::Nullable)
    }

    /// Get a new DType with the given nullability (but otherwise the same as `self`).
    ///
    /// # Panics
    ///
    /// Panics if the dtype has no non-nullable form and `NonNullable` is requested.
    pub fn with_nullability(&self, nullability: Nullability) -> Self {
        match self {
            Null if nullability == Nullability::NonNullable => {
                vortex_panic!("DType::Null cannot be made non-nullable")
            }
            Null => Null,
            Bool(_) => Bool(nullability),
            Primitive(pdt, _) => Primitive(*pdt, nullability),
            Decimal(ddt, _) => Decimal(*ddt, nullability),
            Utf8(_) => Utf8(nullability),
            Binary(_) => Binary(nullability),
            FixedSizeBinary(size, _) => FixedSizeBinary(*size, nullability),
            List(edt, _) => List(Arc::clone(edt), nullability),
            FixedSizeList(edt, size, _) => FixedSizeList(Arc::clone(edt), *size, nullability),
            Map(map, _) => Map(map.clone(), nullability),
            Struct(sf, _) => Struct(sf.clone(), nullability),
            Union(vs, _) => Union(vs.clone(), nullability),
            Variant(_) => Variant(nullability),
            Extension(ext) => Extension(ext.with_nullability(nullability)),
        }
    }

    /// Union the nullability of this `DType` with the other nullability, returning a new `DType`.
    pub fn union_nullability(&self, other: Nullability) -> Self {
        let nullability = self.nullability() | other;
        self.with_nullability(nullability)
    }

    /// Check if `self` and `other` are equal, ignoring nullability.
    pub fn eq_ignore_nullability(&self, other: &Self) -> bool {
        match (self, other) {
            (Null, Null) => true,
            (Bool(_), Bool(_)) => true,
            (Primitive(lhs_ptype, _), Primitive(rhs_ptype, _)) => lhs_ptype == rhs_ptype,
            (Decimal(lhs, _), Decimal(rhs, _)) => lhs == rhs,
            (Utf8(_), Utf8(_)) => true,
            (Binary(_), Binary(_)) => true,
            (FixedSizeBinary(lhs_size, _), FixedSizeBinary(rhs_size, _)) => lhs_size == rhs_size,
            (List(lhs_dtype, _), List(rhs_dtype, _)) => lhs_dtype.eq_ignore_nullability(rhs_dtype),
            (FixedSizeList(lhs_dtype, lhs_size, _), FixedSizeList(rhs_dtype, rhs_size, _)) => {
                lhs_size == rhs_size && lhs_dtype.eq_ignore_nullability(rhs_dtype)
            }
            (Map(lhs, _), Map(rhs, _)) => lhs.eq_ignore_nullability(rhs),
            (Struct(lhs_dtype, _), Struct(rhs_dtype, _)) => {
                lhs_dtype.eq_ignore_nullability(rhs_dtype)
            }
            (Union(lhs, _), Union(rhs, _)) => lhs.eq_ignore_nullability(rhs),
            (Variant(_), Variant(_)) => true,
            (Extension(lhs_extdtype), Extension(rhs_extdtype)) => {
                lhs_extdtype.eq_ignore_nullability(rhs_extdtype)
            }
            _ => false,
        }
    }

    /// Hash this dtype using the same equivalence relation as [`Self::eq_ignore_nullability`].
    pub(crate) fn hash_ignore_nullability<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);

        match self {
            Null | Bool(_) | Utf8(_) | Binary(_) | Variant(_) => {}
            Primitive(ptype, _) => ptype.hash(state),
            Decimal(decimal, _) => decimal.hash(state),
            FixedSizeBinary(size, _) => size.hash(state),
            List(element, _) => element.hash_ignore_nullability(state),
            FixedSizeList(element, size, _) => {
                element.hash_ignore_nullability(state);
                size.hash(state);
            }
            Map(map, _) => map.hash_ignore_nullability(state),
            Struct(fields, _) => fields.hash_ignore_nullability(state),
            Union(variants, _) => variants.hash_ignore_nullability(state),
            Extension(ext) => ext.hash_ignore_nullability(state),
        }
    }

    /// Validates that every [`DType::Struct`] in this type tree has unique sibling field names.
    ///
    /// Older Vortex files may contain duplicate struct field names. Engines that require unique
    /// names can call this method explicitly before binding or scanning.
    ///
    /// # Errors
    ///
    /// Returns an error if any struct in the type tree contains duplicate sibling field names.
    pub fn validate_unique_field_names(&self) -> VortexResult<()> {
        match self {
            Struct(fields, _) => {
                vortex_ensure!(
                    fields.nfields() <= 1 || fields.names().iter().all_unique(),
                    "struct field names must be unique, got {self}"
                );
                for field_dtype in fields.field_dtypes() {
                    field_dtype.validate_unique_field_names()?;
                }
            }
            List(elem, _) | FixedSizeList(elem, ..) => {
                elem.validate_unique_field_names()?;
            }
            Map(map_dtype, _) => {
                map_dtype.key_dtype().validate_unique_field_names()?;
                map_dtype.value_dtype().validate_unique_field_names()?;
            }
            Union(variants, _) => {
                for variant_dtype in variants.variants() {
                    variant_dtype.validate_unique_field_names()?;
                }
            }
            Extension(ext_dtype) => {
                ext_dtype.storage_dtype().validate_unique_field_names()?;
            }
            Null | Bool(_) | Primitive(..) | Decimal(..) | Utf8(_) | Binary(_)
            | FixedSizeBinary(..) | Variant(_) => {}
        }

        Ok(())
    }

    /// Returns `true` if `self` is a subset type of `other, otherwise `false`.
    ///
    /// If `self` is nullable, this means that the other `DType` must also be nullable (since a
    /// nullable type represents more values than a non-nullable type) and equal.
    ///
    /// If `self` is non-nullable, then the other `DType` must be equal ignoring nullabillity.
    ///
    /// We implement this functionality as a complement to `is_superset_of`.
    pub fn eq_with_nullability_subset(&self, other: &Self) -> bool {
        if self.is_nullable() {
            self == other
        } else {
            self.eq_ignore_nullability(other)
        }
    }

    /// Returns `true` if `self` is a superset type of `other, otherwise `false`.
    ///
    /// If `self` is non-nullable, this means that the other `DType` must also be non-nullable
    /// (since a non-nullable type represents less values than a nullable type) and equal.
    ///
    /// If `self` is nullable, then the other `DType` must be equal ignoring nullabillity.
    ///
    /// This function is useful (in the `vortex-array` crate) for determining if an `Array` can
    /// extend a given `ArrayBuilder`: it can only extend it if the `DType` of the builder is a
    /// superset of the `Array`.
    pub fn eq_with_nullability_superset(&self, other: &Self) -> bool {
        if self.is_nullable() {
            self.eq_ignore_nullability(other)
        } else {
            self == other
        }
    }

    /// Check if `self` is a boolean
    pub fn is_boolean(&self) -> bool {
        matches!(self, Bool(_))
    }

    /// Check if `self` is a primitive type
    pub fn is_primitive(&self) -> bool {
        matches!(self, Primitive(_, _))
    }

    /// Returns this [`DType`]'s [`PType`] if it is a primitive type, otherwise panics.
    pub fn as_ptype(&self) -> PType {
        if let Primitive(ptype, _) = self {
            *ptype
        } else {
            vortex_panic!("DType {self} is not a primitive type")
        }
    }

    /// Check if `self` is an unsigned integer
    pub fn is_unsigned_int(&self) -> bool {
        if let Primitive(ptype, _) = self {
            return ptype.is_unsigned_int();
        }
        false
    }

    /// Check if `self` is a signed integer
    pub fn is_signed_int(&self) -> bool {
        if let Primitive(ptype, _) = self {
            return ptype.is_signed_int();
        }
        false
    }

    /// Check if `self` is an integer (signed or unsigned)
    pub fn is_int(&self) -> bool {
        if let Primitive(ptype, _) = self {
            return ptype.is_int();
        }
        false
    }

    /// Check if `self` is a floating point number
    pub fn is_float(&self) -> bool {
        if let Primitive(ptype, _) = self {
            return ptype.is_float();
        }
        false
    }

    /// Check if `self` is a [`DType::Decimal`].
    pub fn is_decimal(&self) -> bool {
        matches!(self, Decimal(..))
    }

    /// Check if `self` is a [`DType::Utf8`]
    pub fn is_utf8(&self) -> bool {
        matches!(self, Utf8(_))
    }

    /// Check if `self` is a [`DType::Binary`]
    pub fn is_binary(&self) -> bool {
        matches!(self, Binary(_))
    }

    /// Check if `self` is a [`DType::FixedSizeBinary`].
    pub fn is_fixed_size_binary(&self) -> bool {
        matches!(self, FixedSizeBinary(..))
    }

    /// Returns the byte width of each value if `self` is a [`DType::FixedSizeBinary`].
    pub fn as_fixed_size_binary_opt(&self) -> Option<u32> {
        match self {
            FixedSizeBinary(size, _) => Some(*size),
            _ => None,
        }
    }

    /// Check if `self` is a [`DType::List`].
    pub fn is_list(&self) -> bool {
        matches!(self, List(_, _))
    }

    /// Check if `self` is a [`DType::FixedSizeList`],
    pub fn is_fixed_size_list(&self) -> bool {
        matches!(self, FixedSizeList(..))
    }

    /// Check if `self` is a [`DType::Map`].
    pub fn is_map(&self) -> bool {
        matches!(self, Map(..))
    }

    /// Check if `self` is a [`DType::Struct`]
    pub fn is_struct(&self) -> bool {
        matches!(self, Struct(_, _))
    }

    /// Check if `self` is a [`DType::Union`] type.
    pub fn is_union(&self) -> bool {
        matches!(self, Union(..))
    }

    /// Check if `self` is a [`DType::Variant`] type
    pub fn is_variant(&self) -> bool {
        matches!(self, Variant(_))
    }

    /// Check if `self` is a [`DType::Extension`] type
    pub fn is_extension(&self) -> bool {
        matches!(self, Extension(_))
    }

    /// Check if `self` is a nested type, i.e. list, fixed size list, struct, or extension of a
    /// recursive type.
    pub fn is_nested(&self) -> bool {
        match self {
            List(..) | FixedSizeList(..) | Map(..) | Struct(..) | Union(..) | Variant(..) => true,
            Extension(ext) => ext.storage_dtype().is_nested(),
            _ => false,
        }
    }

    /// Returns whether the type guarantees at most one distinct non-null value.
    ///
    /// Callers comparing arrays must first establish that their top-level validity masks match.
    /// A null list differs from a valid list of nulls. Within a valid row, child nulls count
    /// as values, so a nullable child can distinguish two otherwise identical rows.
    pub(crate) fn has_one_or_fewer_non_null_values(&self) -> bool {
        match self {
            Null | FixedSizeBinary(0, _) | FixedSizeList(_, 0, _) => true,
            FixedSizeList(element, ..) => element.has_one_or_fewer_values(),
            Struct(fields, _) => fields.field_dtypes().all(Self::has_one_or_fewer_values),
            Union(variants, _) if variants.len() == 1 => {
                variants.variants().all(|arm| arm.has_one_or_fewer_values())
            }
            Extension(ext) => ext.storage_dtype().has_one_or_fewer_non_null_values(),
            _ => false,
        }
    }

    /// Counts null as a possible value when this type occurs inside a container.
    fn has_one_or_fewer_values(&self) -> bool {
        match self {
            Null => true,
            Extension(ext) => ext.storage_dtype().has_one_or_fewer_values(),
            _ => !self.is_nullable() && self.has_one_or_fewer_non_null_values(),
        }
    }

    /// Returns the number of bytes occupied by a single scalar of this fixed-width type.
    ///
    /// Returns `None` for variable-width types and sizes that exceed [`usize::MAX`].
    ///
    /// [`Bool`] is defined as 1 even though a Vortex array may pack Booleans to one bit per element.
    pub fn element_size(&self) -> Option<usize> {
        match self {
            Null => Some(0),
            Bool(_) => Some(1),
            Primitive(ptype, _) => Some(ptype.byte_width()),
            Decimal(decimal, _) => Some(decimal.canonical_values_type().byte_width()),
            FixedSizeBinary(size, _) => Some(*size as usize),
            Utf8(_) | Binary(_) | List(..) | Map(..) => None,
            FixedSizeList(elem_dtype, list_size, _) => {
                elem_dtype.element_size()?.checked_mul(*list_size as usize)
            }
            Struct(fields, ..) => fields
                .field_dtypes()
                .try_fold(0usize, |sum, field| sum.checked_add(field.element_size()?)),
            Union(..) => None,
            Variant(_) => None,
            Extension(ext) => ext.storage_dtype().element_size(),
        }
    }

    /// Check returns the inner decimal type if the dtype is a [`DType::Decimal`].
    pub fn as_decimal_opt(&self) -> Option<&DecimalDType> {
        if let Decimal(decimal, _) = self {
            Some(decimal)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_decimal_opt].
    pub fn into_decimal_opt(self) -> Option<DecimalDType> {
        if let Decimal(decimal, _) = self {
            Some(decimal)
        } else {
            None
        }
    }

    /// Get the inner element dtype if `self` is a [`DType::List`], otherwise returns `None`.
    ///
    /// Note that this does _not_ return `Some` if `self` is a [`DType::FixedSizeList`].
    pub fn as_list_element_opt(&self) -> Option<&Arc<DType>> {
        if let List(edt, _) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_list_element_opt].
    pub fn into_list_element_opt(self) -> Option<Arc<DType>> {
        if let List(edt, _) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Get the inner element dtype if `self` is a [`DType::FixedSizeList`], otherwise returns
    /// `None`.
    ///
    /// Note that this does _not_ return `Some` if `self` is a [`DType::List`].
    pub fn as_fixed_size_list_element_opt(&self) -> Option<&Arc<DType>> {
        if let FixedSizeList(edt, ..) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_fixed_size_list_element_opt].
    pub fn into_fixed_size_list_element_opt(self) -> Option<Arc<DType>> {
        if let FixedSizeList(edt, ..) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Get the [`MapDType`] if `self` is a [`DType::Map`], otherwise `None`.
    pub fn as_map_opt(&self) -> Option<&MapDType> {
        if let Map(map, _) = self {
            Some(map)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_map_opt].
    pub fn into_map_opt(self) -> Option<MapDType> {
        if let Map(map, _) = self {
            Some(map)
        } else {
            None
        }
    }

    /// Get the inner element dtype if `self` is **either** a [`DType::List`] or a
    /// [`DType::FixedSizeList`], otherwise returns `None`
    pub fn as_any_size_list_element_opt(&self) -> Option<&Arc<DType>> {
        if let FixedSizeList(edt, ..) = self {
            Some(edt)
        } else if let List(edt, ..) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_any_size_list_element_opt].
    pub fn into_any_size_list_element_opt(self) -> Option<Arc<DType>> {
        if let FixedSizeList(edt, ..) = self {
            Some(edt)
        } else if let List(edt, ..) = self {
            Some(edt)
        } else {
            None
        }
    }

    /// Returns the [`StructFields`] from a struct [`DType`].
    ///
    /// # Panics
    ///
    /// If the [`DType`] is not a struct.
    pub fn as_struct_fields(&self) -> &StructFields {
        if let Struct(f, _) = self {
            return f;
        }
        vortex_panic!("DType is not a Struct")
    }

    /// Owned version of [Self::as_struct_fields].
    pub fn into_struct_fields(self) -> StructFields {
        if let Struct(f, _) = self {
            return f;
        }
        vortex_panic!("DType is not a Struct")
    }

    /// Get the `StructDType` if `self` is a `StructDType`, otherwise `None`
    pub fn as_struct_fields_opt(&self) -> Option<&StructFields> {
        if let Struct(f, _) = self {
            Some(f)
        } else {
            None
        }
    }

    /// Owned version of [Self::as_struct_fields_opt].
    pub fn into_struct_fields_opt(self) -> Option<StructFields> {
        if let Struct(f, _) = self {
            Some(f)
        } else {
            None
        }
    }

    /// Get the [`UnionVariants`] if `self` is a [`DType::Union`], otherwise [`None`].
    ///
    /// This [`Option`] only represents whether the dtype is a union; Union nullability does not
    /// affect the result.
    pub fn as_union_variants_opt(&self) -> Option<&UnionVariants> {
        if let Union(uv, _) = self {
            Some(uv)
        } else {
            None
        }
    }

    /// Owned version of [`Self::as_union_variants_opt`].
    pub fn into_union_variants_opt(self) -> Option<UnionVariants> {
        if let Union(uv, _) = self {
            Some(uv)
        } else {
            None
        }
    }

    /// Downcast a `DType` to an `ExtDType`
    pub fn as_extension(&self) -> &ExtDTypeRef {
        let Extension(ext) = self else {
            vortex_panic!("DType is not an Extension")
        };
        ext
    }

    /// Get the `ExtDTypeRef` if `self` is an `Extension` type, otherwise `None`
    pub fn as_extension_opt(&self) -> Option<&ExtDTypeRef> {
        if let Extension(ext) = self {
            Some(ext)
        } else {
            None
        }
    }

    /// Convenience method for creating a [`DType::List`].
    pub fn list(dtype: impl Into<DType>, nullability: Nullability) -> Self {
        List(Arc::new(dtype.into()), nullability)
    }

    /// Convenience method for creating a [`DType::Map`].
    ///
    /// # Errors
    ///
    /// Returns an error when the key dtype is nullable.
    pub fn map(
        key: impl Into<DType>,
        value: impl Into<DType>,
        keys_sorted: bool,
        nullability: Nullability,
    ) -> VortexResult<Self> {
        Ok(Map(
            MapDType::try_new(key.into(), value.into(), keys_sorted)?,
            nullability,
        ))
    }

    /// Convenience method for creating a [`DType::Struct`].
    pub fn struct_<I: IntoIterator<Item = (impl Into<FieldName>, impl Into<FieldDType>)>>(
        iter: I,
        nullability: Nullability,
    ) -> Self {
        Struct(StructFields::from_iter(iter), nullability)
    }
}

impl Display for DType {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Null => write!(f, "null"),
            Bool(null) => write!(f, "bool{null}"),
            Primitive(pdt, null) => write!(f, "{pdt}{null}"),
            Decimal(ddt, null) => write!(f, "{ddt}{null}"),
            Utf8(null) => write!(f, "utf8{null}"),
            Binary(null) => write!(f, "binary{null}"),
            FixedSizeBinary(size, null) => write!(f, "fixed_size_binary[{size}]{null}"),
            List(edt, null) => write!(f, "list({edt}){null}"),
            FixedSizeList(edt, size, null) => write!(f, "fixed_size_list({edt})[{size}]{null}"),
            Map(map, null) => write!(f, "{map}{null}"),
            Struct(sf, null) => write!(
                f,
                "{{{}}}{null}",
                sf.names()
                    .iter()
                    .zip(sf.fields())
                    .map(|(field_null, dt)| format!("{field_null}={dt}"))
                    .join(", "),
            ),
            Union(uv, null) => write!(f, "union({uv}){null}"),
            Variant(null) => write!(f, "variant{null}"),
            Extension(ext) => write!(f, "{}", ext),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;
    use std::sync::Arc;

    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::dtype::decimal::DecimalDType;
    use crate::extension::tests::extension_dtype;

    fn hash_ignore_nullability(dtype: &DType) -> u64 {
        let mut hasher = DefaultHasher::new();
        dtype.hash_ignore_nullability(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn test_ext_dtype_eq_ignore_nullability() -> VortexResult<()> {
        let d1 = DType::Extension(extension_dtype(
            vec![0],
            DType::Primitive(PType::I64, Nullable),
        )?);
        let d2 = DType::Extension(extension_dtype(
            vec![0],
            DType::Primitive(PType::I64, NonNullable),
        )?);
        assert!(d1.eq_ignore_nullability(&d2));

        let t1 = DType::Extension(extension_dtype(
            vec![1],
            DType::Primitive(PType::I64, Nullable),
        )?);
        let t2 = DType::Extension(extension_dtype(
            vec![2],
            DType::Primitive(PType::I64, Nullable),
        )?);
        assert!(!t1.eq_ignore_nullability(&t2));
        Ok(())
    }

    #[test]
    fn test_union_dtype_hash_ignores_variant_nullability() -> VortexResult<()> {
        let lhs = DType::Union(
            UnionVariants::try_new(
                ["int", "string"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullable),
                    DType::Utf8(NonNullable),
                ],
                vec![5, 9],
            )?,
            NonNullable,
        );
        let rhs = DType::Union(
            UnionVariants::try_new(
                ["int", "string"].into(),
                vec![
                    DType::Primitive(PType::I32, NonNullable),
                    DType::Utf8(Nullable),
                ],
                vec![5, 9],
            )?,
            NonNullable,
        );

        assert!(lhs.eq_ignore_nullability(&rhs));
        assert_eq!(hash_ignore_nullability(&lhs), hash_ignore_nullability(&rhs));

        Ok(())
    }

    #[test]
    fn test_map_dtype_hash_ignores_entry_nullability() -> VortexResult<()> {
        let lhs = DType::map(
            DType::Primitive(PType::I32, NonNullable),
            DType::Utf8(NonNullable),
            true,
            NonNullable,
        )?;
        let rhs = DType::map(
            DType::Primitive(PType::I32, NonNullable),
            DType::Utf8(Nullable),
            true,
            Nullable,
        )?;

        assert!(lhs.eq_ignore_nullability(&rhs));
        assert_eq!(hash_ignore_nullability(&lhs), hash_ignore_nullability(&rhs));

        Ok(())
    }

    #[test]
    fn element_size_null() {
        assert_eq!(DType::Null.element_size(), Some(0));
    }

    #[test]
    fn element_size_bool() {
        assert_eq!(DType::Bool(NonNullable).element_size(), Some(1));
    }

    #[test]
    fn element_size_primitives() {
        assert_eq!(
            DType::Primitive(PType::U8, NonNullable).element_size(),
            Some(1)
        );
        assert_eq!(
            DType::Primitive(PType::I32, NonNullable).element_size(),
            Some(4)
        );
        assert_eq!(
            DType::Primitive(PType::F64, NonNullable).element_size(),
            Some(8)
        );
    }

    #[test]
    fn element_size_decimal() {
        let decimal = DecimalDType::new(10, 2);
        // precision 10 -> DecimalType::I64 -> 8 bytes
        assert_eq!(DType::Decimal(decimal, NonNullable).element_size(), Some(8));
    }

    #[test]
    fn element_size_fixed_size_binary() {
        assert_eq!(
            DType::FixedSizeBinary(16, NonNullable).element_size(),
            Some(16)
        );
        assert_eq!(DType::FixedSizeBinary(0, Nullable).element_size(), Some(0));
    }

    #[test]
    fn fixed_size_binary_eq_ignore_nullability() {
        let a = DType::FixedSizeBinary(4, NonNullable);
        assert!(a.eq_ignore_nullability(&DType::FixedSizeBinary(4, Nullable)));
        assert!(!a.eq_ignore_nullability(&DType::FixedSizeBinary(8, NonNullable)));
        assert!(!a.eq_ignore_nullability(&DType::Binary(NonNullable)));
        assert_eq!(
            hash_ignore_nullability(&a),
            hash_ignore_nullability(&DType::FixedSizeBinary(4, Nullable))
        );
        assert_eq!(a.to_string(), "fixed_size_binary[4]");
        assert_eq!(a.as_nullable().to_string(), "fixed_size_binary[4]?");
    }

    #[test]
    fn singleton_list_counts_child_nulls() {
        let empty = DType::FixedSizeBinary(0, NonNullable);
        let nullable = DType::FixedSizeList(Arc::new(empty.clone()), 2, Nullable);
        assert!(nullable.has_one_or_fewer_non_null_values());

        let nullable_child = DType::FixedSizeList(Arc::new(empty.as_nullable()), 2, NonNullable);
        assert!(!nullable_child.has_one_or_fewer_non_null_values());
    }

    #[test]
    fn element_size_fixed_size_list() {
        let elem = Arc::new(DType::Primitive(PType::F64, NonNullable));
        assert_eq!(
            DType::FixedSizeList(Arc::clone(&elem), 1000, NonNullable).element_size(),
            Some(8000)
        );

        assert_eq!(
            DType::FixedSizeList(
                Arc::new(DType::FixedSizeList(elem, 20, NonNullable)),
                1000,
                NonNullable
            )
            .element_size(),
            Some(160_000)
        );
    }

    #[test]
    fn element_size_extension() {
        assert_eq!(
            DType::Extension(
                extension_dtype(vec![], DType::Primitive(PType::I32, NonNullable),)
                    .expect("build foreign extension dtype"),
            )
            .element_size(),
            Some(4)
        );
    }

    #[test]
    fn element_size_variable_width() {
        assert_eq!(DType::Utf8(NonNullable).element_size(), None);
        assert_eq!(DType::Binary(NonNullable).element_size(), None);
        assert_eq!(
            DType::List(
                Arc::new(DType::Primitive(PType::I32, NonNullable)),
                NonNullable
            )
            .element_size(),
            None
        );
    }

    #[test]
    #[should_panic(expected = "DType::Null cannot be made non-nullable")]
    fn null_as_nonnullable_panics() {
        DType::Null.as_nonnullable();
    }

    #[test]
    fn validate_unique_field_names_accepts_valid_dtypes() -> VortexResult<()> {
        let i32_dt = DType::Primitive(PType::I32, NonNullable);
        DType::struct_([] as [(&str, DType); 0], NonNullable).validate_unique_field_names()?;
        DType::struct_([("a", i32_dt.clone())], NonNullable).validate_unique_field_names()?;

        let nested = DType::struct_(
            [
                ("a", i32_dt.clone()),
                (
                    "b",
                    DType::list(
                        DType::struct_([("a", i32_dt.clone())], Nullable),
                        NonNullable,
                    ),
                ),
                (
                    "m",
                    DType::map(
                        DType::struct_([("a", i32_dt.clone())], NonNullable),
                        DType::struct_([("a", i32_dt)], Nullable),
                        false,
                        NonNullable,
                    )?,
                ),
            ],
            NonNullable,
        );
        nested.validate_unique_field_names()
    }

    #[test]
    fn validate_unique_field_names_rejects_duplicates() -> VortexResult<()> {
        let i32_dt = DType::Primitive(PType::I32, NonNullable);
        let dup = DType::struct_([("x", i32_dt.clone()), ("x", i32_dt.clone())], NonNullable);

        let err = dup.validate_unique_field_names().unwrap_err().to_string();
        assert!(err.contains("struct field names must be unique, got {x=i32, x=i32}"));

        let invalid = [
            DType::struct_([("nested", dup.clone())], NonNullable),
            DType::list(dup.clone(), NonNullable),
            DType::FixedSizeList(Arc::new(dup.clone()), 2, NonNullable),
            DType::map(dup.clone(), i32_dt.clone(), false, NonNullable)?,
            DType::map(i32_dt, dup.clone(), false, NonNullable)?,
            DType::Union(
                UnionVariants::new(["v"].into(), vec![dup.clone()])?,
                NonNullable,
            ),
            DType::Extension(extension_dtype(vec![], dup)?),
        ];

        for dtype in invalid {
            assert!(dtype.validate_unique_field_names().is_err());
        }

        Ok(())
    }
}
