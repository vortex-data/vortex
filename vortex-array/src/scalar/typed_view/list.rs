// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ListScalar`] typed view implementation.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::sync::Arc;

use itertools::Itertools;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;

use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::scalar::PValue;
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
        if let (DType::FixedSizeList(elem, size, _), DType::FixedSizeBinary(width, _)) =
            (self.dtype(), dtype)
            && size == width
            && matches!(
                elem.as_ref(),
                DType::Primitive(PType::U8, Nullability::NonNullable)
            )
        {
            let elements = self
                .elements
                .ok_or_else(|| vortex_err!("nullness should be handled in Scalar::cast"))?;
            let mut bytes = Vec::with_capacity(elements.len());
            for element in elements {
                let Some(ScalarValue::Primitive(PValue::U8(byte))) = element else {
                    vortex_bail!(
                        "Expected non-null U8 element when casting FixedSizeList to FixedSizeBinary"
                    );
                };
                bytes.push(*byte);
            }
            return Scalar::try_new(
                dtype.clone(),
                Some(ScalarValue::Binary(ByteBuffer::from(bytes))),
            );
        }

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
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hash;
    use std::hash::Hasher;
    use std::sync::Arc;

    use super::*;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;

    #[test]
    fn test_empty_list() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let list_scalar = Scalar::list_empty(element_dtype, Nullability::NonNullable);

        let list = list_scalar.as_list();
        assert_eq!(list.len(), 0);
        assert!(list.is_empty());
        assert!(!list.is_null());
    }

    #[test]
    fn test_null_list() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::Nullable));
        let null = Scalar::null(DType::List(element_dtype, Nullability::Nullable));

        let list = null.as_list();
        assert!(list.is_empty());
        assert!(list.is_null());
    }

    #[test]
    fn test_list_element_access() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(10i32, Nullability::NonNullable),
            Scalar::primitive(20i32, Nullability::NonNullable),
            Scalar::primitive(30i32, Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let list = list_scalar.as_list();
        assert_eq!(list.len(), 3);
        assert!(!list.is_empty());
        assert!(!list.is_null());

        // Test element access
        let elem0 = list.element(0).unwrap();
        assert_eq!(elem0.as_primitive().typed_value::<i32>().unwrap(), 10);

        let elem1 = list.element(1).unwrap();
        assert_eq!(elem1.as_primitive().typed_value::<i32>().unwrap(), 20);

        let elem2 = list.element(2).unwrap();
        assert_eq!(elem2.as_primitive().typed_value::<i32>().unwrap(), 30);

        // Test out of bounds
        assert!(list.element(3).is_none());
    }

    #[test]
    fn test_list_elements() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(100i32, Nullability::NonNullable),
            Scalar::primitive(200i32, Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let list = list_scalar.as_list();
        let elements = list.elements().unwrap();

        assert_eq!(elements.len(), 2);
        assert_eq!(
            elements[0].as_primitive().typed_value::<i32>().unwrap(),
            100
        );
        assert_eq!(
            elements[1].as_primitive().typed_value::<i32>().unwrap(),
            200
        );
    }

    #[test]
    fn test_list_display() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let list = list_scalar.as_list();
        let display = format!("{list}");
        assert_eq!(display, "[1i32, 2i32]");
    }

    #[test]
    fn test_list_equality() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children1 = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let list_scalar1 = Scalar::list(
            Arc::clone(&element_dtype),
            children1,
            Nullability::NonNullable,
        );

        let children2 = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let list_scalar2 = Scalar::list(element_dtype, children2, Nullability::NonNullable);

        let list1 = list_scalar1.as_list();
        let list2 = list_scalar2.as_list();

        assert_eq!(list1, list2);
    }

    #[test]
    fn test_list_inequality() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children1 = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let list_scalar1 = Scalar::list(
            Arc::clone(&element_dtype),
            children1,
            Nullability::NonNullable,
        );

        let children2 = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(3i32, Nullability::NonNullable),
        ];
        let list_scalar2 = Scalar::list(element_dtype, children2, Nullability::NonNullable);

        let list1 = list_scalar1.as_list();
        let list2 = list_scalar2.as_list();

        assert_ne!(list1, list2);
    }

    #[test]
    fn test_list_partial_ord() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));

        let children1 = vec![Scalar::primitive(1i32, Nullability::NonNullable)];
        let list_scalar1 = Scalar::list(
            Arc::clone(&element_dtype),
            children1,
            Nullability::NonNullable,
        );

        let children2 = vec![Scalar::primitive(2i32, Nullability::NonNullable)];
        let list_scalar2 = Scalar::list(element_dtype, children2, Nullability::NonNullable);

        let list1 = list_scalar1.as_list();
        let list2 = list_scalar2.as_list();

        assert!(list1 < list2);
    }

    #[test]
    fn test_list_partial_ord_different_types() {
        let element_dtype1 = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let element_dtype2 = Arc::new(DType::Primitive(PType::I64, Nullability::NonNullable));

        let children1 = vec![Scalar::primitive(1i32, Nullability::NonNullable)];
        let list_scalar1 = Scalar::list(element_dtype1, children1, Nullability::NonNullable);

        let children2 = vec![Scalar::primitive(1i64, Nullability::NonNullable)];
        let list_scalar2 = Scalar::list(element_dtype2, children2, Nullability::NonNullable);

        let list1 = list_scalar1.as_list();
        let list2 = list_scalar2.as_list();

        assert!(list1.partial_cmp(&list2).is_none());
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
    fn test_vec_conversion() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(10i32, Nullability::NonNullable),
            Scalar::primitive(20i32, Nullability::NonNullable),
            Scalar::primitive(30i32, Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let vec: Vec<i32> = Vec::try_from(&list_scalar).unwrap();
        assert_eq!(vec, vec![10, 20, 30]);
    }

    #[test]
    fn test_vec_conversion_empty_list() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::Nullable));
        let list_scalar = Scalar::list_empty(element_dtype, Nullability::Nullable);

        let result: VortexResult<Vec<i32>> = Vec::try_from(&list_scalar);
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_list_cast() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(1i32, Nullability::NonNullable),
            Scalar::primitive(2i32, Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let list = list_scalar.as_list();

        // Cast to list with i64 elements
        let target_dtype = DType::List(
            Arc::new(DType::Primitive(PType::I64, Nullability::NonNullable)),
            Nullability::NonNullable,
        );

        let casted = list
            .cast_with_mode(&target_dtype, StructCastMode::ByPosition)
            .unwrap();
        let casted_list = casted.as_list();

        assert_eq!(casted_list.len(), 2);
        let elem0 = casted_list.element(0).unwrap();
        assert_eq!(elem0.as_primitive().typed_value::<i64>().unwrap(), 1);
    }

    #[test]
    #[should_panic(expected = "tried to create list of i32 with values of type i64")]
    fn test_list_wrong_element_type_panic() {
        let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let children = vec![
            Scalar::primitive(1i64, Nullability::NonNullable), // Wrong type!
        ];
        Scalar::list(element_dtype, children, Nullability::NonNullable);
    }

    #[test]
    fn test_try_from_wrong_dtype() {
        let scalar = Scalar::primitive(42i32, Nullability::NonNullable);
        assert!(scalar.as_list_opt().is_none());
    }

    #[test]
    fn test_string_list() {
        let element_dtype = Arc::new(DType::Utf8(Nullability::NonNullable));
        let children = vec![
            Scalar::utf8("hello".to_string(), Nullability::NonNullable),
            Scalar::utf8("world".to_string(), Nullability::NonNullable),
        ];
        let list_scalar = Scalar::list(element_dtype, children, Nullability::NonNullable);

        let list = list_scalar.as_list();
        assert_eq!(list.len(), 2);

        let elem0 = list.element(0).unwrap();
        assert_eq!(elem0.as_utf8().value().unwrap().as_str(), "hello");

        let elem1 = list.element(1).unwrap();
        assert_eq!(elem1.as_utf8().value().unwrap().as_str(), "world");
    }

    #[test]
    fn test_nested_lists() {
        let inner_element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
        let inner_list_dtype = Arc::new(DType::List(
            Arc::clone(&inner_element_dtype),
            Nullability::NonNullable,
        ));

        let inner_list1 = Scalar::list(
            Arc::clone(&inner_element_dtype),
            vec![
                Scalar::primitive(1i32, Nullability::NonNullable),
                Scalar::primitive(2i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );

        let inner_list2 = Scalar::list(
            inner_element_dtype,
            vec![
                Scalar::primitive(3i32, Nullability::NonNullable),
                Scalar::primitive(4i32, Nullability::NonNullable),
            ],
            Nullability::NonNullable,
        );

        let outer_list = Scalar::list(
            inner_list_dtype,
            vec![inner_list1, inner_list2],
            Nullability::NonNullable,
        );

        let list = outer_list.as_list();
        assert_eq!(list.len(), 2);

        let nested_list = list.element(0).unwrap();
        let nested = nested_list.as_list();
        assert_eq!(nested.len(), 2);
    }
}
