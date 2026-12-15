// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Common dtypes for conditional branches.
//!
//! Branches can introduce nulls independently at each level of a nested value.
//! The merged dtype must represent either choice without converting non-null values.

use std::sync::Arc;

use crate::dtype::DType;
use crate::dtype::StructFields;

impl DType {
    /// Merges nullability recursively through lists, fixed-size lists, structs and maps.
    ///
    /// [`Self::Null`] makes the other dtype nullable at that level. Two null dtypes stay
    /// null. Maps retain sorted keys only when both guarantee the same sorted key dtype.
    ///
    /// Returns `None` for incompatible shapes or leaf types. Union variants and extension
    /// storage must match exactly apart from the outer nullability of the union or extension.
    pub fn merge_nullability(&self, other: &Self) -> Option<Self> {
        if self == other {
            return Some(self.clone());
        }

        let nullability = self.nullability() | other.nullability();
        match (self, other) {
            (Self::Null, dtype) | (dtype, Self::Null) => Some(dtype.as_nullable()),
            (Self::List(lhs, _), Self::List(rhs, _)) => {
                Some(Self::list(lhs.merge_nullability(rhs)?, nullability))
            }
            (Self::FixedSizeList(lhs, size, _), Self::FixedSizeList(rhs, other_size, _))
                if size == other_size =>
            {
                Some(Self::FixedSizeList(
                    Arc::new(lhs.merge_nullability(rhs)?),
                    *size,
                    nullability,
                ))
            }
            (Self::Struct(lhs, _), Self::Struct(rhs, _)) if lhs.names() == rhs.names() => {
                let fields = lhs
                    .fields()
                    .zip(rhs.fields())
                    .map(|(left, right)| left.merge_nullability(&right))
                    .collect::<Option<Vec<_>>>()?;
                Some(Self::Struct(
                    StructFields::new(lhs.names().clone(), fields),
                    nullability,
                ))
            }
            (Self::Map(lhs, _), Self::Map(rhs, _)) => Self::map(
                lhs.key_dtype().merge_nullability(&rhs.key_dtype())?,
                lhs.value_dtype().merge_nullability(&rhs.value_dtype())?,
                lhs.keys_sorted() && rhs.keys_sorted() && lhs.key_dtype() == rhs.key_dtype(),
                nullability,
            )
            .ok(),
            _ => {
                // Only the outer nullability can change for unions and extensions.
                let merged = self.with_nullability(nullability);
                (merged == other.with_nullability(nullability)).then_some(merged)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_error::VortexResult;

    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype;

    #[test]
    fn test_merge_requires_matching_shapes_and_leaf_types() {
        let list = |size| DType::FixedSizeList(Arc::new(DType::Null), size, NonNullable);
        assert_eq!(list(1).merge_nullability(&list(2)), None);

        let field = |name: &'static str| DType::struct_([(name, DType::Null)], NonNullable);
        assert_eq!(field("a").merge_nullability(&field("b")), None);

        let ints = |ptype| DType::list(DType::Primitive(ptype, Nullable), NonNullable);
        assert_eq!(ints(PType::I32).merge_nullability(&ints(PType::I64)), None);
    }

    #[test]
    fn test_merge_only_widens_outer_union_and_extension_nullability() -> VortexResult<()> {
        let union = |dtype| -> VortexResult<DType> {
            let variants = UnionVariants::try_new(["a"].into(), vec![dtype], vec![1])?;
            Ok(DType::Union(variants, NonNullable))
        };
        let extension = |dtype| -> VortexResult<DType> {
            let storage = DType::list(dtype, NonNullable);
            Ok(DType::Extension(extension_dtype(vec![], storage)?))
        };
        let required = DType::Bool(NonNullable);
        let optional = DType::Bool(Nullable);
        for (lhs, rhs) in [
            (union(required.clone())?, union(optional.clone())?),
            (extension(required)?, extension(optional)?),
        ] {
            assert_eq!(lhs.merge_nullability(&rhs), None);
            let nullable = lhs.as_nullable();
            assert_eq!(lhs.merge_nullability(&nullable), Some(nullable));
        }
        Ok(())
    }
}
