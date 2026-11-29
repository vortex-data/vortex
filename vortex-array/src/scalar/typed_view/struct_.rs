// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`StructScalar`] typed view implementation.

use std::cmp::Ordering;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use itertools::Itertools;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;

use crate::dtype::DType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::StructFields;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;

/// A scalar value representing a struct with named fields.
///
/// This type provides a view into a struct scalar value, which can contain
/// named fields with different types, or be null.
#[derive(Debug, Clone, Copy)]
pub struct StructScalar<'a> {
    /// The data type of this scalar.
    dtype: &'a DType,
    /// The field values, or [`None`] if the entire struct is null.
    fields: Option<&'a [Option<ScalarValue>]>,
}

impl Display for StructScalar<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match &self.fields {
            None => write!(f, "null"),
            Some(fields) => {
                write!(f, "{{")?;
                let formatted_fields = self
                    .names()
                    .iter()
                    .zip_eq(self.struct_fields().fields())
                    .zip_eq(fields.iter())
                    .map(|((name, dtype), value)| {
                        let val = Scalar::try_new(dtype, value.clone())
                            .vortex_expect("unable to construct a struct `Scalar`");
                        format!("{name}: {val}")
                    })
                    .format(", ");
                write!(f, "{formatted_fields}")?;
                write!(f, "}}")
            }
        }
    }
}

impl PartialEq for StructScalar<'_> {
    fn eq(&self, other: &Self) -> bool {
        if !self.dtype.eq_ignore_nullability(other.dtype) {
            return false;
        }

        match (self.fields_iter(), other.fields_iter()) {
            (Some(lhs), Some(rhs)) => lhs.zip(rhs).all(|(l_s, r_s)| l_s == r_s),
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
        }
    }
}

impl Eq for StructScalar<'_> {}

/// Ord is not implemented since it's undefined for different field DTypes
impl PartialOrd for StructScalar<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if !self.dtype.eq_ignore_nullability(other.dtype) {
            return None;
        }

        match (self.fields_iter(), other.fields_iter()) {
            (Some(lhs), Some(rhs)) => {
                for (l_s, r_s) in lhs.zip(rhs) {
                    match l_s.partial_cmp(&r_s)? {
                        Ordering::Equal => continue,
                        Ordering::Less => return Some(Ordering::Less),
                        Ordering::Greater => return Some(Ordering::Greater),
                    }
                }
            }
            (None, None) => return Some(Ordering::Equal),
            (Some(_), None) => return Some(Ordering::Greater),
            (None, Some(_)) => return Some(Ordering::Less),
        }

        Some(Ordering::Equal)
    }
}

impl Hash for StructScalar<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dtype.hash_ignore_nullability(state);
        if let Some(fields) = self.fields_iter() {
            for f in fields {
                f.hash(state);
            }
        }
    }
}

impl<'a> StructScalar<'a> {
    /// Creates a new [`StructScalar`] from a [`DType`] and optional [`ScalarValue`].
    pub(crate) fn try_new(dtype: &'a DType, value: Option<&'a ScalarValue>) -> VortexResult<Self> {
        if !matches!(dtype, DType::Struct(..)) {
            vortex_bail!("Expected struct scalar, found {}", dtype)
        }

        Ok(Self {
            dtype,
            fields: value.map(|value| value.as_list()),
        })
    }

    /// Returns the data type of this struct scalar.
    #[inline]
    pub fn dtype(&self) -> &'a DType {
        self.dtype
    }

    /// Returns the struct field definitions.
    #[inline]
    pub fn struct_fields(&self) -> &StructFields {
        self.dtype
            .as_struct_fields_opt()
            .vortex_expect("StructScalar always has struct dtype")
    }

    /// Returns the field names of the struct.
    pub fn names(&self) -> &FieldNames {
        self.struct_fields().names()
    }

    /// Returns true if the struct is null.
    pub fn is_null(&self) -> bool {
        self.fields.is_none()
    }

    /// Returns the field with the given name as a scalar.
    ///
    /// Returns None if the field doesn't exist.
    pub fn field(&self, name: impl AsRef<str>) -> Option<Scalar> {
        let idx = self.struct_fields().find(name)?;
        self.field_by_idx(idx)
    }

    // TODO(connor): This should have the opposite behavior: It should panic if the field index is
    // out of bounds, and it should return None if it is null.
    /// Returns the field at the given index as a scalar.
    ///
    /// Returns None if the index is out of bounds.
    ///
    /// # Panics
    ///
    /// Panics if the struct is null.
    pub fn field_by_idx(&self, idx: usize) -> Option<Scalar> {
        let fields = self
            .fields
            .vortex_expect("Can't take field out of null struct scalar");
        Some(
            // SAFETY: We assume that the struct `DType` correctly describes the struct values.
            unsafe {
                Scalar::new_unchecked(
                    self.struct_fields().field_by_index(idx)?,
                    fields[idx].clone(),
                )
            },
        )
    }

    /// Returns the fields of the struct scalar, or None if the scalar is null.
    pub fn fields_iter(&self) -> Option<impl ExactSizeIterator<Item = Scalar>> {
        let fields = self.fields?;
        Some(
            fields
                .iter()
                .zip(self.struct_fields().fields())
                .map(|(v, dtype)| {
                    // SAFETY: We assume that the struct `DType` correctly describes the struct
                    // values.
                    unsafe { Scalar::new_unchecked(dtype, v.clone()) }
                }),
        )
    }

    /// Casts this struct scalar to another struct type.
    ///
    /// When the source and target have identical field names in the same order, fields are cast
    /// positionally. Otherwise, fields are matched by name (reordering, dropping extra source
    /// fields, and filling missing nullable target fields with null), matching `StructArray` cast
    /// semantics.
    ///
    /// # Errors
    ///
    /// Returns an error if the target type is not a struct, if an added target field is
    /// non-nullable, or if any matched field cast fails.
    pub fn cast(&self, dtype: &DType) -> VortexResult<Scalar> {
        let DType::Struct(st, _) = dtype else {
            vortex_bail!(
                "Cannot cast struct to {}: struct can only be cast to struct",
                dtype
            )
        };
        let own_st = self.struct_fields();

        let Some(fs) = self.fields else {
            check_struct_cast_added_fields(self.dtype(), dtype)?;
            return Scalar::try_new(dtype.clone(), None);
        };

        let fields = if own_st.names() == st.names() {
            fs.iter()
                .enumerate()
                .map(|(i, f)| {
                    Scalar::try_new(
                        own_st
                            .field_by_index(i)
                            .vortex_expect("Iterating over scalar fields"),
                        f.clone(),
                    )?
                    .cast(
                        &st.field_by_index(i)
                            .vortex_expect("Iterating over scalar fields"),
                    )
                    .map(|s| s.into_value())
                })
                .collect::<VortexResult<Vec<_>>>()?
        } else {
            map_struct_cast_fields(own_st, st)
                .into_iter()
                .zip(st.fields())
                .map(|(src_idx, target_dtype)| match src_idx {
                    None => {
                        vortex_ensure!(
                            target_dtype.is_nullable(),
                            "CAST for struct only supports added nullable fields"
                        );
                        Ok(None)
                    }
                    Some(src_idx) => Scalar::try_new(
                        own_st
                            .field_by_index(src_idx)
                            .vortex_expect("valid source field index"),
                        fs[src_idx].clone(),
                    )?
                    .cast(&target_dtype)
                    .map(|s| s.into_value()),
                })
                .collect::<VortexResult<Vec<_>>>()?
        };
        Scalar::try_new(dtype.clone(), Some(ScalarValue::Tuple(fields)))
    }

    /// Projects this struct scalar to include only the specified fields.
    ///
    /// # Errors
    ///
    /// Returns an error if the struct cannot be projected or if a field is not found.
    pub fn project(&self, projection: &[FieldName]) -> VortexResult<Scalar> {
        let struct_dtype = self
            .dtype
            .as_struct_fields_opt()
            .ok_or_else(|| vortex_err!("Not a struct dtype"))?;
        let projected_dtype = DType::Struct(
            struct_dtype.project(projection)?,
            self.dtype().nullability(),
        );

        let Some(fs) = self.fields else {
            return Ok(Scalar::null(projected_dtype));
        };

        let new_fields = ScalarValue::Tuple(
            projection
                .iter()
                .map(|name| {
                    struct_dtype
                        .find(name)
                        .vortex_expect("DType has been successfully projected already")
                })
                .map(|i| fs[i].clone())
                .collect(),
        );

        Scalar::try_new(projected_dtype, Some(new_fields))
    }
}

/// Maps each target struct field to the matching source field index by `(name, occurrence)`,
/// or `None` when the target field has no remaining source field with the same name.
pub(crate) fn map_struct_cast_fields(
    source: &StructFields,
    target: &StructFields,
) -> Vec<Option<usize>> {
    let mut used = vec![false; source.nfields()];
    target
        .names()
        .iter()
        .map(|target_name| {
            let src_idx = source
                .names()
                .iter()
                .enumerate()
                .find(|&(i, name)| !used[i] && name == target_name)
                .map(|(i, _)| i);
            if let Some(i) = src_idx {
                used[i] = true;
            }
            src_idx
        })
        .collect()
}

/// Recursively checks that any target struct field absent from `source` (including inside
/// nested structs, lists, fixed-size lists, and maps) is nullable, matching
/// [`struct_cast_fields`](crate::arrays::struct_::compute::cast::struct_cast_fields).
pub(crate) fn check_struct_cast_added_fields(source: &DType, target: &DType) -> VortexResult<()> {
    match (source, target) {
        (DType::Struct(src_fields, _), DType::Struct(target_fields, _)) => {
            if src_fields.names() == target_fields.names() {
                for (src_dtype, target_dtype) in src_fields.fields().zip(target_fields.fields()) {
                    check_struct_cast_added_fields(&src_dtype, &target_dtype)?;
                }
            } else {
                for (src_idx, target_dtype) in map_struct_cast_fields(src_fields, target_fields)
                    .into_iter()
                    .zip(target_fields.fields())
                {
                    match src_idx {
                        None => {
                            vortex_ensure!(
                                target_dtype.is_nullable(),
                                "CAST for struct only supports added nullable fields"
                            );
                        }
                        Some(i) => {
                            let src_dtype = src_fields
                                .field_by_index(i)
                                .vortex_expect("valid source field index");
                            check_struct_cast_added_fields(&src_dtype, &target_dtype)?;
                        }
                    }
                }
            }
        }
        (DType::List(src_elem, _), DType::List(dst_elem, _))
        | (DType::FixedSizeList(src_elem, ..), DType::FixedSizeList(dst_elem, ..))
        | (DType::List(src_elem, _), DType::FixedSizeList(dst_elem, ..))
        | (DType::FixedSizeList(src_elem, ..), DType::List(dst_elem, ..)) => {
            check_struct_cast_added_fields(src_elem, dst_elem)?;
        }
        (DType::Map(src_map, _), DType::Map(dst_map, _)) => {
            check_struct_cast_added_fields(&src_map.key_dtype(), &dst_map.key_dtype())?;
            check_struct_cast_added_fields(&src_map.value_dtype(), &dst_map.value_dtype())?;
        }
        _ => {}
    }
    Ok(())
}

impl Scalar {
    /// Creates a new struct scalar with the given fields, checking dtypes at runtime.
    pub fn struct_(dtype: DType, children: impl IntoIterator<Item = Scalar>) -> Self {
        let DType::Struct(struct_fields, _) = &dtype else {
            vortex_panic!("Expected struct dtype, found {}", dtype);
        };

        let children: Vec<Scalar> = children.into_iter().collect();
        let field_dtypes = struct_fields.field_dtypes();
        if children.len() != field_dtypes.len() {
            vortex_panic!(
                "Struct has {} fields but {} children were provided",
                field_dtypes.len(),
                children.len()
            );
        }

        for (idx, (child, expected_dtype)) in children.iter().zip(field_dtypes).enumerate() {
            if child.dtype() != expected_dtype {
                vortex_panic!(
                    "Field {} expected dtype {} but got {}",
                    idx,
                    expected_dtype,
                    child.dtype()
                );
            }
        }

        let value_children: Vec<_> = children.into_iter().map(|x| x.into_value()).collect();

        // SAFETY: Each child is a valid `Scalar` whose dtype equals its field dtype.
        unsafe { Self::new_unchecked(dtype, Some(ScalarValue::Tuple(value_children))) }
    }

    /// Creates a new struct scalar from an iterator of field scalars, skipping dtype checks.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `dtype` is `DType::Struct`
    /// - The iterator yields exactly as many scalars as `dtype` has fields
    /// - Each scalar's dtype matches the corresponding field dtype in `dtype`
    pub unsafe fn struct_unchecked(
        dtype: DType,
        children: impl IntoIterator<Item = Scalar>,
    ) -> Self {
        let value_children: Vec<_> = children.into_iter().map(|s| s.into_value()).collect();
        unsafe { Self::new_unchecked(dtype, Some(ScalarValue::Tuple(value_children))) }
    }
}

#[cfg(test)]
mod tests {
    use std::hash::DefaultHasher;
    use std::sync::Arc;

    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::struct_::StructArrayExt;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::scalar::PValue;

    fn setup_types() -> (DType, DType, DType) {
        let f0_dt = DType::Primitive(PType::I32, Nullability::NonNullable);
        let f1_dt = DType::Utf8(Nullability::NonNullable);
        let dtype = DType::Struct(
            StructFields::new(["a", "b"].into(), vec![f0_dt.clone(), f1_dt.clone()]),
            Nullability::Nullable,
        );
        (f0_dt, f1_dt, dtype)
    }

    #[test]
    #[should_panic(expected = "Can't take field out of null struct scalar")]
    fn test_struct_scalar_null_field_access_panics() {
        let (_, _, dtype) = setup_types();
        drop(Scalar::null(dtype).as_struct().field_by_idx(0));
    }

    #[test]
    #[should_panic(expected = "Expected struct dtype")]
    fn test_struct_scalar_wrong_dtype() {
        Scalar::struct_(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::primitive::<i32>(1, Nullability::NonNullable)],
        );
    }

    #[test]
    #[should_panic(expected = "Struct has 2 fields but 1 children were provided")]
    fn test_struct_scalar_wrong_child_count() {
        let (_, _, dtype) = setup_types();
        Scalar::struct_(
            dtype,
            vec![Scalar::primitive::<i32>(1, Nullability::NonNullable)],
        );
    }

    #[test]
    #[should_panic(expected = "Field 0 expected dtype i32 but got utf8")]
    fn test_struct_scalar_wrong_child_dtype() {
        let (_, _, dtype) = setup_types();
        Scalar::struct_(
            dtype,
            vec![
                Scalar::utf8("wrong", Nullability::NonNullable),
                Scalar::utf8("hello", Nullability::NonNullable),
            ],
        );
    }

    #[test]
    fn test_struct_accessors_project_and_errors() -> VortexResult<()> {
        let (f0_dt, f1_dt, dtype) = setup_types();
        let scalar = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive::<i32>(42, Nullability::NonNullable),
                Scalar::utf8("hello", Nullability::NonNullable),
            ],
        );

        let s = scalar.as_struct();
        assert_eq!(s.field_by_idx(0).unwrap().dtype(), &f0_dt);
        assert_eq!(s.field_by_idx(1).unwrap().dtype(), &f1_dt);
        assert!(s.field_by_idx(10).is_none());
        assert_eq!(
            s.field("a").unwrap().as_primitive().typed_value::<i32>(),
            Some(42)
        );
        assert_eq!(
            s.field("b").unwrap().as_utf8().value().unwrap().as_str(),
            "hello"
        );
        assert!(s.field("c").is_none());
        assert_eq!(s.fields_iter().unwrap().len(), 2);

        // Project non-null and null structs.
        let projected = s.project(&["b".into()])?;
        assert_eq!(projected.as_struct().names().len(), 1);
        assert_eq!(
            projected
                .as_struct()
                .field("b")
                .unwrap()
                .as_utf8()
                .value()
                .unwrap()
                .as_str(),
            "hello"
        );

        let null_scalar = Scalar::null(dtype);
        assert!(null_scalar.as_struct().is_null());
        assert!(null_scalar.as_struct().fields_iter().is_none());
        let null_projected = null_scalar.as_struct().project(&["a".into()])?;
        assert!(null_projected.is_null());
        assert_eq!(
            null_projected.dtype(),
            &DType::struct_(
                [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::Nullable,
            )
        );

        // Non-struct dtype rejections.
        let non_struct = DType::Primitive(PType::I32, Nullability::NonNullable);
        assert!(
            StructScalar::try_new(&non_struct, Some(&ScalarValue::Primitive(PValue::I32(42))))
                .is_err()
        );
        assert!(scalar.as_struct().cast(&non_struct).is_err());

        // Different struct schemas are incomparable via PartialOrd.
        let other = Scalar::struct_(
            DType::struct_(
                [("c", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            ),
            vec![Scalar::from(1i32)],
        );
        assert_eq!(scalar.as_struct().partial_cmp(&other.as_struct()), None);
        Ok(())
    }

    #[test]
    fn test_struct_cast_schema_evolution_matches_struct_array() -> VortexResult<()> {
        let src_dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I64, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let src = Scalar::struct_(src_dtype, vec![Scalar::from(1i32), Scalar::from(2i64)]);

        // Reordering fields must match by name (not positionally swap values).
        let reordered_dtype = DType::struct_(
            [
                ("b", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let reordered = src.cast(&reordered_dtype)?;
        assert_eq!(
            reordered
                .as_struct()
                .field("b")
                .unwrap()
                .as_primitive()
                .typed_value::<i64>(),
            Some(2)
        );
        assert_eq!(
            reordered
                .as_struct()
                .field("a")
                .unwrap()
                .as_primitive()
                .typed_value::<i32>(),
            Some(1)
        );

        // Verify ConstantArray::cast matches Canonical StructArray::cast on reordered fields.
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let const_casted = ConstantArray::new(src.clone(), 1)
            .into_array()
            .cast(reordered_dtype.clone())?
            .execute_scalar(0, &mut ctx)?;
        let struct_casted = ConstantArray::new(src.clone(), 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(reordered_dtype)?
            .execute_scalar(0, &mut ctx)?;
        assert_eq!(const_casted, reordered);
        assert_eq!(struct_casted, reordered);

        // Dropping a field and adding a nullable field fills the added field with null.
        let evolved_dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I64, Nullability::NonNullable)),
                ("c", DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let evolved = src.cast(&evolved_dtype)?;
        assert_eq!(
            evolved
                .as_struct()
                .field("a")
                .unwrap()
                .as_primitive()
                .typed_value::<i64>(),
            Some(1)
        );
        assert!(evolved.as_struct().field("c").unwrap().is_null());

        // Renaming fields with the same field count matches by name (not positionally).
        let renamed_nullable = DType::struct_(
            [
                ("x", DType::Primitive(PType::I32, Nullability::Nullable)),
                ("y", DType::Primitive(PType::I64, Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let renamed = src.cast(&renamed_nullable)?;
        assert!(renamed.as_struct().field("x").unwrap().is_null());
        assert!(renamed.as_struct().field("y").unwrap().is_null());
        let struct_renamed = ConstantArray::new(src.clone(), 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(renamed_nullable)?
            .execute_scalar(0, &mut ctx)?;
        assert_eq!(struct_renamed, renamed);

        let renamed_nonnull = DType::struct_(
            [
                ("x", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("y", DType::Primitive(PType::I64, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        assert!(src.cast(&renamed_nonnull).is_err());

        // Adding a non-nullable field is rejected.
        let added_nonnull = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("c", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        assert!(src.cast(&added_nonnull).is_err());

        // Null nullable struct cast to nullable struct adding a non-nullable field is rejected
        // by both Scalar::cast and StructScalar::cast (matching StructArray::cast).
        let null_struct = Scalar::null(DType::struct_(
            [("a", DType::Primitive(PType::I32, Nullability::Nullable))],
            Nullability::Nullable,
        ));
        let nullable_added_nonnull = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::Nullable)),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ],
            Nullability::Nullable,
        );
        let err = null_struct.cast(&nullable_added_nonnull).unwrap_err();
        assert!(
            err.to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{err}"
        );
        let err = null_struct
            .as_struct()
            .cast(&nullable_added_nonnull)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{err}"
        );
        // Adding a nullable field to a null struct succeeds with a typed null.
        let nullable_added_nullable = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::Nullable)),
                ("b", DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
            Nullability::Nullable,
        );
        let null_evolved = null_struct.as_struct().cast(&nullable_added_nullable)?;
        assert!(null_evolved.is_null());
        assert_eq!(null_evolved.dtype(), &nullable_added_nullable);

        // Direct StructScalar::cast on null to non-nullable struct returns Err instead of panicking.
        assert!(null_struct.as_struct().cast(&added_nonnull).is_err());

        // Repeated field names match by occurrence rather than overwriting later occurrences.
        let dup_src_dtype = DType::Struct(
            StructFields::new(
                ["x", "x", "old"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::Nullable),
                ],
            ),
            Nullability::NonNullable,
        );
        let dup_dst_dtype = DType::Struct(
            StructFields::new(
                ["x", "x", "new"].into(),
                vec![
                    DType::Primitive(PType::I64, Nullability::NonNullable),
                    DType::Primitive(PType::I64, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::Nullable),
                ],
            ),
            Nullability::NonNullable,
        );
        let dup_src = Scalar::struct_(
            dup_src_dtype,
            [
                Scalar::from(1_i32),
                Scalar::from(2_i32),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ],
        );
        let dup_scalar = dup_src.cast(&dup_dst_dtype)?;
        let dup_fields = dup_scalar
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect::<Vec<_>>();
        assert_eq!(
            dup_fields,
            vec![
                Scalar::from(1_i64),
                Scalar::from(2_i64),
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            ]
        );
        let dup_arr = ConstantArray::new(dup_src.clone(), 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(dup_dst_dtype)?
            .execute::<Canonical>(&mut ctx)?
            .into_array();
        assert_eq!(dup_arr.execute_scalar(0, &mut ctx)?, dup_scalar);

        // An extra non-nullable occurrence of an existing name is treated as an added field.
        let dup_extra_nonnull = DType::Struct(
            StructFields::new(
                ["x", "x", "x"].into(),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        );
        assert!(dup_src.cast(&dup_extra_nonnull).is_err());
        Ok(())
    }

    #[test]
    fn test_struct_cast_added_fields_nested_and_containers() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        // Null outer struct recursively validates added non-nullable fields in nested child structs.
        let nested_src_dtype = DType::struct_(
            [(
                "inner",
                DType::struct_(
                    [("x", DType::Primitive(PType::I32, Nullability::NonNullable))],
                    Nullability::NonNullable,
                ),
            )],
            Nullability::Nullable,
        );
        let nested_dst_dtype = DType::struct_(
            [(
                "inner",
                DType::Struct(
                    StructFields::new(
                        ["x", "x"].into(),
                        vec![
                            DType::Primitive(PType::I32, Nullability::NonNullable),
                            DType::Primitive(PType::I32, Nullability::NonNullable),
                        ],
                    ),
                    Nullability::NonNullable,
                ),
            )],
            Nullability::Nullable,
        );
        let nested_null = Scalar::null(nested_src_dtype);
        let scalar_err = nested_null.cast(&nested_dst_dtype).unwrap_err();
        assert!(
            scalar_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{scalar_err}"
        );
        // ConstantArray::cast propagates the added-field error directly without materializing.
        let const_err = ConstantArray::new(nested_null.clone(), 1)
            .into_array()
            .cast(nested_dst_dtype.clone())
            .and_then(|a| a.execute::<Canonical>(&mut ctx))
            .unwrap_err();
        let mat_err = ConstantArray::new(nested_null, 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(nested_dst_dtype)
            .and_then(|a| a.execute::<Canonical>(&mut ctx))
            .and_then(|c| {
                c.into_struct()
                    .unmasked_field(0)
                    .clone()
                    .execute::<Canonical>(&mut ctx)
            })
            .unwrap_err();
        assert!(
            const_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{const_err}"
        );
        assert!(
            mat_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{mat_err}"
        );

        // Container-nested structs (e.g. List<Struct>) are also validated on null scalars.
        let list_src = Scalar::null(DType::List(
            Arc::new(DType::struct_(
                [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            )),
            Nullability::Nullable,
        ));
        let list_dst = DType::List(
            Arc::new(DType::struct_(
                [
                    ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                    ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ],
                Nullability::NonNullable,
            )),
            Nullability::Nullable,
        );
        let list_err = list_src.cast(&list_dst).unwrap_err();
        assert!(
            list_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{list_err}"
        );
        // Non-null empty collections also reject added non-nullable struct fields consistently.
        let empty_list = Scalar::list_empty(
            Arc::new(DType::struct_(
                [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
                Nullability::NonNullable,
            )),
            Nullability::NonNullable,
        );
        let empty_scalar_err = empty_list.cast(&list_dst).unwrap_err();
        let empty_const_err = ConstantArray::new(empty_list, 1)
            .into_array()
            .cast(list_dst)
            .and_then(|a| a.execute::<Canonical>(&mut ctx))
            .unwrap_err();
        assert!(
            empty_scalar_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{empty_scalar_err}"
        );
        assert!(
            empty_const_err
                .to_string()
                .contains("CAST for struct only supports added nullable fields"),
            "{empty_const_err}"
        );
        Ok(())
    }

    #[test]
    fn test_struct_hash_ignores_nested_nullability() {
        let nullable_dtype = DType::Struct(
            StructFields::new(
                ["value"].into(),
                vec![DType::Primitive(PType::I32, Nullability::Nullable)],
            ),
            Nullability::NonNullable,
        );
        let non_nullable_dtype = DType::Struct(
            StructFields::new(
                ["value"].into(),
                vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
            ),
            Nullability::NonNullable,
        );
        let nullable = Scalar::struct_(
            nullable_dtype,
            [Scalar::primitive(42_i32, Nullability::Nullable)],
        );
        let non_nullable = Scalar::struct_(
            non_nullable_dtype,
            [Scalar::primitive(42_i32, Nullability::NonNullable)],
        );
        let nullable = nullable.as_struct();
        let non_nullable = non_nullable.as_struct();

        assert_eq!(nullable, non_nullable);

        let mut nullable_hasher = DefaultHasher::new();
        nullable.hash(&mut nullable_hasher);
        let mut non_nullable_hasher = DefaultHasher::new();
        non_nullable.hash(&mut non_nullable_hasher);
        assert_eq!(nullable_hasher.finish(), non_nullable_hasher.finish());
    }

    #[test]
    fn test_struct_ordering_direction() {
        let dtype = DType::struct_(
            [
                ("a", DType::Primitive(PType::I32, Nullability::NonNullable)),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let smaller = Scalar::struct_(dtype.clone(), [Scalar::from(1i32), Scalar::from(10i32)]);
        let larger = Scalar::struct_(dtype, [Scalar::from(1i32), Scalar::from(20i32)]);

        assert_ne!(smaller.as_struct(), larger.as_struct());
        assert_eq!(
            smaller.as_struct().partial_cmp(&larger.as_struct()),
            Some(Ordering::Less)
        );
        assert_eq!(
            larger.as_struct().partial_cmp(&smaller.as_struct()),
            Some(Ordering::Greater)
        );
    }
}
