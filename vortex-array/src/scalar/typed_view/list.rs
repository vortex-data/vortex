// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ListScalar`] typed view implementation.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::sync::Arc;

use itertools::Itertools;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;

use crate::dtype::DType;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::StructCastMode;
use crate::scalar::check_struct_cast_dtypes;

/// A scalar value representing a list or fixed-size list (array) of elements.
///
/// We use the same [`ListScalar`] to represent both variants since a single list scalar's data is
/// identical to a single fixed-size list scalar.
///
/// This type provides a view into a list or fixed-size list scalar value which can contain zero or
/// more elements of the same type, or be null. If the `dtype` is a [`FixedSizeList`], then the
/// number of `elements` is equal to the `size` field of the [`FixedSizeList`].
///
/// [`FixedSizeList`]: DType::FixedSizeList
#[derive(Debug, Clone, Copy)]
pub struct ListScalar<'a> {
    /// The data type of this scalar.
    dtype: &'a DType,
    /// A convenience field so that we do not have to unwrap and check the top-level `dtype` field
    /// every time we want to access this.
    element_dtype: &'a Arc<DType>,
    /// The elements of the list. `None` if the entire list is null.
    /// Each element is `Option<ScalarValue>` where `None` represents a null element within the
    /// list.
    elements: Option<&'a [Option<ScalarValue>]>,
}

impl Display for ListScalar<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match &self.elements {
            None => write!(f, "null"),
            Some(elems) => {
                let type_str: &dyn Display = if let DType::FixedSizeList(_, size, _) = self.dtype {
                    &format!("fixed_size<{size}>")
                } else {
                    &""
                };

                write!(
                    f,
                    "{type_str}[{}]",
                    elems
                        .iter()
                        .map(|e| Scalar::try_new(self.element_dtype().clone(), e.clone())
                            .vortex_expect("`ListScalar` is already a valid `Scalar`"))
                        .format(", ")
                )
            }
        }
    }
}

impl PartialEq for ListScalar<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.dtype.eq_ignore_nullability(other.dtype) && self.elements() == other.elements()
    }
}

impl Eq for ListScalar<'_> {}

/// Ord is not implemented since it's undefined for different element DTypes
impl PartialOrd for ListScalar<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if !self
            .element_dtype
            .eq_ignore_nullability(other.element_dtype)
        {
            return None;
        }
        self.elements().partial_cmp(&other.elements())
    }
}

impl Hash for ListScalar<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.dtype.hash_ignore_nullability(state);
        self.elements().hash(state);
    }
}

impl<'a> ListScalar<'a> {
    /// Attempts to create a new [`ListScalar`] from a [`DType`] and optional [`ScalarValue`].
    ///
    /// # Errors
    ///
    /// Returns an error if the data type is not a [`DType::List`] or [`DType::FixedSizeList`].
    pub fn try_new(dtype: &'a DType, value: Option<&'a ScalarValue>) -> VortexResult<Self> {
        let element_dtype = dtype
            .as_any_size_list_element_opt()
            .ok_or_else(|| vortex_err!("Expected list scalar, found {}", dtype))?;

        Ok(Self {
            dtype,
            element_dtype,
            elements: value.map(|v| v.as_list()),
        })
    }

    /// Returns the data type of this list scalar.
    #[inline]
    pub fn dtype(&self) -> &'a DType {
        self.dtype
    }

    /// Returns the number of elements in the list.
    ///
    /// Returns 0 if the list is null.
    #[inline]
    pub fn len(&self) -> usize {
        self.elements.as_ref().map(|e| e.len()).unwrap_or(0)
    }

    /// Returns true if the list has no elements or is null.
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self.elements.as_ref() {
            None => true,
            Some(l) => l.is_empty(),
        }
    }

    /// Returns true if the list is null.
    #[inline]
    pub fn is_null(&self) -> bool {
        self.elements.is_none()
    }

    /// Returns the data type of the list's elements.
    pub fn element_dtype(&self) -> &DType {
        self.dtype
            .as_any_size_list_element_opt()
            .unwrap_or_else(|| vortex_panic!("`ListScalar` somehow had dtype {}", self.dtype))
            .as_ref()
    }

    /// Returns the element at the given index as a scalar.
    ///
    /// Returns None if the list is null or the index is out of bounds.
    pub fn element(&self, idx: usize) -> Option<Scalar> {
        self.elements.and_then(|l| l.get(idx)).map(|value| {
            // SAFETY: `ListScalar` is already a valid `Scalar`.
            unsafe { Scalar::new_unchecked(self.element_dtype().clone(), value.clone()) }
        })
    }

    /// Returns the values of the list's elements, `None` for a null element, without building a
    /// scalar for each.
    ///
    /// Returns None if the list is null.
    pub fn element_values(&self) -> Option<&'a [Option<ScalarValue>]> {
        self.elements
    }

    /// Returns all elements in the list as a vector of scalars.
    ///
    /// Returns None if the list is null.
    pub fn elements(&self) -> Option<Vec<Scalar>> {
        self.elements.map(|elems| {
            elems
                .iter()
                .map(|e| {
                    // SAFETY: `ListScalar` is already a valid `Scalar`.
                    unsafe { Scalar::new_unchecked(self.element_dtype().clone(), e.clone()) }
                })
                .collect_vec()
        })
    }

    /// Casts the list to the target [`DType`] using `mode` for nested struct fields.
    ///
    /// # Panics
    ///
    /// Panics if the target [`DType`] is not a [`List`] or [`FixedSizeList`], or if trying to cast
    /// to a [`FixedSizeList`] with the incorrect number of elements.
    ///
    /// [`List`]: DType::List
    /// [`FixedSizeList`]: DType::FixedSizeList
    pub(crate) fn cast_with_mode(
        &self,
        dtype: &DType,
        mode: StructCastMode,
    ) -> VortexResult<Scalar> {
        let target_element_dtype = dtype
            .as_any_size_list_element_opt()
            .ok_or_else(|| {
                vortex_err!(
                    "Cannot cast {} to {}: list can only be cast to a list or fixed-size list",
                    self.dtype(),
                    dtype
                )
            })?
            .as_ref();

        if let DType::FixedSizeList(_, size, _) = dtype
            && *size as usize != self.len()
        {
            vortex_bail!(
                "tried to cast to a `FixedSizeList[{size}]` but had {} elements",
                self.len()
            )
        }

        let elements = self
            .elements
            .ok_or_else(|| vortex_err!("nullness should be handled in Scalar::cast"))?;
        if elements.is_empty() {
            check_struct_cast_dtypes(self.element_dtype.as_ref(), target_element_dtype, mode)?;
        }

        Scalar::try_new(
            dtype.clone(),
            Some(ScalarValue::Tuple(
                elements
                    .iter()
                    .map(|element| {
                        // Recursively cast the elements of the list.
                        Scalar::try_new(DType::clone(self.element_dtype), element.clone())?
                            .cast_with_mode(target_element_dtype, mode)
                            .map(|x| x.into_value())
                    })
                    .collect::<VortexResult<Vec<Option<ScalarValue>>>>()?,
            )),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::hash::DefaultHasher;
    use std::hash::Hasher;
    use std::sync::Arc;

    use super::*;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;

    #[test]
    fn test_list_accessors_display_and_vec_conversions() -> VortexResult<()> {
        let elem = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));

        let empty = Scalar::list_empty(Arc::clone(&elem), Nullability::NonNullable);
        assert!(empty.as_list().is_empty());
        assert!(!empty.as_list().is_null());
        assert!(Vec::<i32>::try_from(&empty)?.is_empty());

        let null = Scalar::null(DType::List(Arc::clone(&elem), Nullability::Nullable));
        assert!(null.as_list().is_empty());
        assert!(null.as_list().is_null());

        let list_scalar = Scalar::list(
            Arc::clone(&elem),
            vec![
                Scalar::primitive(10i32, Nullability::NonNullable),
                Scalar::primitive(20i32, Nullability::NonNullable),
                Scalar::primitive(30i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );
        let list = list_scalar.as_list();
        assert_eq!(list.len(), 3);
        assert_eq!(
            list.element(0).unwrap().as_primitive().typed_value::<i32>(),
            Some(10)
        );
        assert_eq!(
            list.element(2).unwrap().as_primitive().typed_value::<i32>(),
            Some(30)
        );
        assert!(list.element(3).is_none());
        assert_eq!(list.elements().unwrap().len(), 3);
        assert_eq!(format!("{list}"), "[10i32, 20i32, 30i32]");
        assert_eq!(Vec::<i32>::try_from(&list_scalar)?, vec![10, 20, 30]);

        // Different element dtypes are incomparable via PartialOrd.
        let i64_list = Scalar::list(
            Arc::new(DType::Primitive(PType::I64, Nullability::NonNullable)),
            vec![Scalar::primitive(1i64, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
        assert!(list.partial_cmp(&i64_list.as_list()).is_none());
        assert!(Scalar::from(42i32).as_list_opt().is_none());
        Ok(())
    }

    #[test]
    #[should_panic(expected = "tried to create list of i32 with values of type i64")]
    fn test_list_wrong_element_type_panic() {
        Scalar::list(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            vec![Scalar::primitive(1i64, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
    }

    #[test]
    fn test_list_hash_ignores_nested_nullability() {
        let nullable = Scalar::list(
            DType::Primitive(PType::I32, Nullability::Nullable),
            vec![Scalar::primitive(42_i32, Nullability::Nullable)],
            Nullability::NonNullable,
        );
        let non_nullable = Scalar::list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::primitive(42_i32, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
        let nullable = nullable.as_list();
        let non_nullable = non_nullable.as_list();

        assert_eq!(nullable, non_nullable);

        let mut nullable_hasher = DefaultHasher::new();
        nullable.hash(&mut nullable_hasher);
        let mut non_nullable_hasher = DefaultHasher::new();
        non_nullable.hash(&mut non_nullable_hasher);
        assert_eq!(nullable_hasher.finish(), non_nullable_hasher.finish());
    }

    #[test]
    fn test_list_and_fsl_ordering_direction() {
        let elem = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));

        let smaller_list = Scalar::list(
            Arc::clone(&elem),
            vec![Scalar::from(1i32), Scalar::from(2i32)],
            Nullability::NonNullable,
        );
        let larger_list = Scalar::list(
            Arc::clone(&elem),
            vec![Scalar::from(1i32), Scalar::from(3i32)],
            Nullability::NonNullable,
        );
        assert_ne!(smaller_list.as_list(), larger_list.as_list());
        assert_eq!(
            smaller_list.as_list().partial_cmp(&larger_list.as_list()),
            Some(Ordering::Less)
        );
        assert_eq!(
            larger_list.as_list().partial_cmp(&smaller_list.as_list()),
            Some(Ordering::Greater)
        );

        let smaller_fsl = Scalar::fixed_size_list(
            Arc::clone(&elem),
            vec![Scalar::from(1i32), Scalar::from(2i32)],
            Nullability::NonNullable,
        );
        let larger_fsl = Scalar::fixed_size_list(
            elem,
            vec![Scalar::from(1i32), Scalar::from(3i32)],
            Nullability::NonNullable,
        );
        assert_ne!(smaller_fsl.as_list(), larger_fsl.as_list());
        assert_eq!(
            smaller_fsl.as_list().partial_cmp(&larger_fsl.as_list()),
            Some(Ordering::Less)
        );
        assert_eq!(
            larger_fsl.as_list().partial_cmp(&smaller_fsl.as_list()),
            Some(Ordering::Greater)
        );
    }
}
