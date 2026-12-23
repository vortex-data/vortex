// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`StructScalar`] typed view implementation.

use std::cmp::Ordering;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use itertools::Itertools;
use smallvec::SmallVec;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_utils::aliases::hash_map::HashMap;

use crate::dtype::DType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::StructFields;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::StructCastMode;
use crate::scalar::map_cast_preserves_sortedness;
use crate::scalar_fn::builtin::cast::check_extension_cast_with_mode;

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

    /// Casts this struct scalar to another struct type by field position.
    ///
    /// Use [`Self::cast_with_mode`] with [`StructCastMode::ByName`] to match fields by name.
    ///
    /// # Errors
    ///
    /// Returns an error if the target type is not a struct, if the number of fields differs, or if
    /// any field cast fails.
    pub fn cast(&self, dtype: &DType) -> VortexResult<Scalar> {
        self.cast_with_mode(dtype, StructCastMode::ByPosition)
    }

    /// Casts this struct scalar to another struct type using the given [`StructCastMode`].
    ///
    /// - [`StructCastMode::ByPosition`]: matches fields by index; source and target must have the
    ///   same number of fields.
    /// - [`StructCastMode::ByName`]: matches fields by `(name, occurrence)`, reordering fields,
    ///   dropping unmatched source fields, and filling unmatched nullable target fields with null.
    ///
    /// # Errors
    ///
    /// Returns an error if the target type is not a struct, if `self` is null and `dtype` is
    /// non-nullable, if fields cannot be matched under `mode`, or if any field cast fails.
    pub fn cast_with_mode(&self, dtype: &DType, mode: StructCastMode) -> VortexResult<Scalar> {
        let DType::Struct(st, _) = dtype else {
            vortex_bail!(
                "Cannot cast struct to {}: struct can only be cast to struct",
                dtype
            )
        };
        let own_st = self.struct_fields();

        let Some(fs) = self.fields else {
            check_extension_cast_with_mode(self.dtype(), dtype, mode)?;
            check_struct_cast_dtypes(self.dtype(), dtype, mode)?;
            return Scalar::try_new(dtype.clone(), None);
        };

        let mut fields = Vec::with_capacity(st.nfields());
        visit_struct_cast_fields(own_st, st, mode, |src_idx, target_dtype| {
            let value = match src_idx {
                None => {
                    vortex_ensure!(
                        target_dtype.is_nullable(),
                        "CAST for struct only supports added nullable fields"
                    );
                    None
                }
                Some(src_idx) => Scalar::try_new(
                    own_st
                        .field_by_index(src_idx)
                        .vortex_expect("valid source field index"),
                    fs[src_idx].clone(),
                )?
                .cast_with_mode(&target_dtype, mode)?
                .into_value(),
            };
            fields.push(value);
            Ok(())
        })?;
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
    if source.names() == target.names() {
        return (0..source.nfields()).map(Some).collect();
    }

    let mut positions: HashMap<&FieldName, SmallVec<[usize; 1]>> =
        HashMap::with_capacity(source.nfields());
    for (i, name) in source.names().as_ref().iter().enumerate().rev() {
        positions.entry(name).or_default().push(i);
    }
    target
        .names()
        .iter()
        .map(|target_name| positions.get_mut(target_name).and_then(SmallVec::pop))
        .collect()
}

/// Walks each target struct field paired with its optional source field index under `mode`.
///
/// Under [`StructCastMode::ByPosition`], returns an error if `source` and `target` have different
/// field counts; otherwise yields `(Some(i), target_dtype)` for each index `i`.
/// Under [`StructCastMode::ByName`], yields `(src_idx, target_dtype)` using occurrence-order name
/// matching, where `None` indicates an added field.
pub(crate) fn visit_struct_cast_fields(
    source: &StructFields,
    target: &StructFields,
    mode: StructCastMode,
    mut on_field: impl FnMut(Option<usize>, DType) -> VortexResult<()>,
) -> VortexResult<()> {
    match mode {
        StructCastMode::ByPosition => {
            if source.nfields() != target.nfields() {
                vortex_bail!(
                    "Cannot cast between structs with different number of fields: {} and {}",
                    source.nfields(),
                    target.nfields()
                );
            }
            for (i, target_dtype) in target.fields().enumerate() {
                on_field(Some(i), target_dtype)?;
            }
        }
        StructCastMode::ByName => {
            for (src_idx, target_dtype) in map_struct_cast_fields(source, target)
                .into_iter()
                .zip(target.fields())
            {
                on_field(src_idx, target_dtype)?;
            }
        }
    }
    Ok(())
}

/// Checks nested schema requirements even for null scalars and empty containers, where
/// per-element casting never runs.
pub(crate) fn check_struct_cast_dtypes(
    source: &DType,
    target: &DType,
    mode: StructCastMode,
) -> VortexResult<()> {
    match (source, target) {
        (DType::Struct(src_fields, _), DType::Struct(target_fields, _)) => {
            visit_struct_cast_fields(src_fields, target_fields, mode, |src_idx, target_dtype| {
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
                        check_struct_cast_dtypes(&src_dtype, &target_dtype, mode)?;
                    }
                }
                Ok(())
            })?;
        }
        (DType::FixedSizeList(_, from, _), DType::FixedSizeList(_, to, _)) if from != to => {
            vortex_bail!("Cannot cast fixed-size lists of width {from} to width {to}");
        }
        (DType::List(src_elem, _), DType::List(dst_elem, _))
        | (DType::FixedSizeList(src_elem, ..), DType::FixedSizeList(dst_elem, ..))
        | (DType::List(src_elem, _), DType::FixedSizeList(dst_elem, ..))
        | (DType::FixedSizeList(src_elem, ..), DType::List(dst_elem, ..)) => {
            check_struct_cast_dtypes(src_elem, dst_elem, mode)?;
        }
        (DType::Map(src_map, _), DType::Map(dst_map, _)) => {
            vortex_ensure!(
                map_cast_preserves_sortedness(src_map, dst_map),
                "Cannot cast {source} to {target}: cannot guarantee sorted map keys"
            );
            check_struct_cast_dtypes(&src_map.key_dtype(), &dst_map.key_dtype(), mode)?;
            check_struct_cast_dtypes(&src_map.value_dtype(), &dst_map.value_dtype(), mode)?;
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
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hash;
    use std::hash::Hasher;
    use std::sync::Arc;

    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::*;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType::I32;
    use crate::dtype::PType::I64;
    use crate::dtype::StructFields;
    use crate::dtype::extension::ForeignExtDType;
    use crate::scalar::PValue;
    use crate::validity::Validity;

    fn setup_types() -> (DType, DType, DType) {
        let f0_dt = DType::Primitive(I32, Nullability::NonNullable);
        let f1_dt = DType::Utf8(Nullability::NonNullable);

        let dtype = DType::Struct(
            StructFields::new(["a", "b"].into(), vec![f0_dt.clone(), f1_dt.clone()]),
            Nullability::Nullable,
        );

        (f0_dt, f1_dt, dtype)
    }

    #[test]
    #[should_panic(expected = "Can't take field out of null struct scalar")]
    fn test_struct_scalar_null() {
        let (_, _, dtype) = setup_types();

        let scalar = Scalar::null(dtype);

        drop(scalar.as_struct().field_by_idx(0));
    }

    #[test]
    fn test_struct_scalar_non_null() {
        let (f0_dt, f1_dt, dtype) = setup_types();

        let f0_val = Scalar::primitive::<i32>(1, Nullability::NonNullable);
        let f1_val = Scalar::utf8("hello", Nullability::NonNullable);

        let f0_val_null = Scalar::primitive::<i32>(1, Nullability::Nullable);
        let f1_val_null = Scalar::utf8("hello", Nullability::Nullable);

        let scalar = Scalar::struct_(dtype, vec![f0_val, f1_val]);

        let scalar_f0 = scalar.as_struct().field_by_idx(0);
        assert!(scalar_f0.is_some());
        let scalar_f0 = scalar_f0.unwrap();
        assert_eq!(scalar_f0.value(), f0_val_null.value());
        assert_eq!(scalar_f0.dtype(), &f0_dt);

        let scalar_f1 = scalar.as_struct().field_by_idx(1);
        assert!(scalar_f1.is_some());
        let scalar_f1 = scalar_f1.unwrap();
        assert_eq!(scalar_f1.value(), f1_val_null.value());
        assert_eq!(scalar_f1.dtype(), &f1_dt);
    }

    #[test]
    #[should_panic(expected = "Expected struct dtype")]
    fn test_struct_scalar_wrong_dtype() {
        let dtype = DType::Primitive(I32, Nullability::NonNullable);
        let scalar = Scalar::primitive::<i32>(1, Nullability::NonNullable);

        Scalar::struct_(dtype, vec![scalar]);
    }

    #[test]
    #[should_panic(expected = "Struct has 2 fields but 1 children were provided")]
    fn test_struct_scalar_wrong_child_count() {
        let (_, _, dtype) = setup_types();
        let f0_val = Scalar::primitive::<i32>(1, Nullability::NonNullable);

        Scalar::struct_(dtype, vec![f0_val]);
    }

    #[test]
    #[should_panic(expected = "Field 0 expected dtype i32 but got utf8")]
    fn test_struct_scalar_wrong_child_dtype() {
        let (_, _, dtype) = setup_types();
        let f0_val = Scalar::utf8("wrong", Nullability::NonNullable);
        let f1_val = Scalar::utf8("hello", Nullability::NonNullable);

        Scalar::struct_(dtype, vec![f0_val, f1_val]);
    }

    #[test]
    fn test_struct_field_by_name() {
        let (_, _, dtype) = setup_types();
        let f0_val = Scalar::primitive::<i32>(42, Nullability::NonNullable);
        let f1_val = Scalar::utf8("world", Nullability::NonNullable);

        let scalar = Scalar::struct_(dtype, vec![f0_val, f1_val]);

        // Get field by name
        let field_a = scalar.as_struct().field("a");
        assert!(field_a.is_some());
        assert_eq!(
            field_a
                .unwrap()
                .as_primitive()
                .typed_value::<i32>()
                .unwrap(),
            42
        );

        let field_b = scalar.as_struct().field("b");
        assert!(field_b.is_some());
        assert_eq!(
            field_b.unwrap().as_utf8().value().cloned().unwrap(),
            "world".into()
        );

        // Non-existent field
        let field_c = scalar.as_struct().field("c");
        assert!(field_c.is_none());
    }

    #[test]
    fn test_struct_fields() {
        let (_, _, dtype) = setup_types();
        let f0_val = Scalar::primitive::<i32>(100, Nullability::NonNullable);
        let f1_val = Scalar::utf8("test", Nullability::NonNullable);

        let scalar = Scalar::struct_(dtype, vec![f0_val, f1_val]);

        let fields = scalar
            .as_struct()
            .fields_iter()
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].as_primitive().typed_value::<i32>().unwrap(), 100);
        assert_eq!(fields[1].as_utf8().value().cloned().unwrap(), "test".into());
    }

    #[test]
    fn test_struct_null_fields() {
        let (_, _, dtype) = setup_types();
        let null_scalar = Scalar::null(dtype);

        assert!(null_scalar.as_struct().is_null());
        assert!(null_scalar.as_struct().fields_iter().is_none());
    }

    #[test]
    fn test_struct_cast_to_struct() {
        // Create source struct
        let source_fields = StructFields::new(
            ["x", "y"].into(),
            vec![
                DType::Primitive(I32, Nullability::NonNullable),
                DType::Primitive(I32, Nullability::NonNullable),
            ],
        );
        let source_dtype = DType::Struct(source_fields, Nullability::NonNullable);

        // Create target struct with different field types
        let target_fields = StructFields::new(
            ["x", "y"].into(),
            vec![
                DType::Primitive(I64, Nullability::NonNullable),
                DType::Primitive(I64, Nullability::NonNullable),
            ],
        );
        let target_dtype = DType::Struct(target_fields, Nullability::NonNullable);

        let f0 = Scalar::primitive::<i32>(42, Nullability::NonNullable);
        let f1 = Scalar::primitive::<i32>(123, Nullability::NonNullable);
        let source_scalar = Scalar::struct_(source_dtype, vec![f0, f1]);

        // Cast to target type
        let result = source_scalar.as_struct().cast(&target_dtype).unwrap();
        assert_eq!(result.dtype(), &target_dtype);

        let fields = result
            .as_struct()
            .fields_iter()
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(fields[0].as_primitive().typed_value::<i64>().unwrap(), 42);
        assert_eq!(fields[1].as_primitive().typed_value::<i64>().unwrap(), 123);
    }

    #[test]
    fn test_struct_cast_mismatched_fields() {
        let source_fields = StructFields::new(
            ["a"].into(),
            vec![DType::Primitive(I32, Nullability::NonNullable)],
        );
        let source_dtype = DType::Struct(source_fields, Nullability::NonNullable);

        let target_fields = StructFields::new(
            ["a", "b"].into(),
            vec![
                DType::Primitive(I32, Nullability::NonNullable),
                DType::Primitive(I32, Nullability::NonNullable),
            ],
        );
        let target_dtype = DType::Struct(target_fields, Nullability::NonNullable);

        let scalar = Scalar::struct_(
            source_dtype,
            vec![Scalar::primitive::<i32>(1, Nullability::NonNullable)],
        );

        let result = scalar.as_struct().cast(&target_dtype);
        assert!(result.is_err());
    }

    #[test]
    fn test_struct_cast_to_non_struct() {
        let (_, _, dtype) = setup_types();
        let scalar = Scalar::struct_(
            dtype,
            vec![
                Scalar::primitive::<i32>(1, Nullability::NonNullable),
                Scalar::utf8("test", Nullability::NonNullable),
            ],
        );

        let result = scalar
            .as_struct()
            .cast(&DType::Primitive(I32, Nullability::NonNullable));
        assert!(result.is_err());
    }

    #[test]
    fn test_struct_project() {
        let (_, _, dtype) = setup_types();
        let f0_val = Scalar::primitive::<i32>(42, Nullability::NonNullable);
        let f1_val = Scalar::utf8("hello", Nullability::NonNullable);

        let scalar = Scalar::struct_(dtype, vec![f0_val, f1_val]);

        // Project to only field "b"
        let projected = scalar.as_struct().project(&["b".into()]).unwrap();
        let projected_struct = projected.as_struct();

        assert_eq!(projected_struct.names().len(), 1);
        assert_eq!(projected_struct.names()[0].as_ref(), "b");

        let fields = projected_struct.fields_iter().unwrap().collect::<Vec<_>>();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].as_utf8().value().unwrap().as_str(), "hello");
    }

    #[test]
    fn test_struct_project_null() {
        let (_, _, dtype) = setup_types();
        let null_scalar = Scalar::null(dtype);

        let projected = null_scalar.as_struct().project(&["a".into()]).unwrap();
        assert!(projected.as_struct().is_null());
        assert_eq!(
            projected.dtype(),
            &DType::struct_(
                [("a", DType::Primitive(I32, Nullability::NonNullable))],
                Nullability::Nullable,
            )
        );
    }

    #[test]
    fn test_struct_equality() {
        let (_, _, dtype) = setup_types();

        let scalar1 = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive::<i32>(1, Nullability::NonNullable),
                Scalar::utf8("test", Nullability::NonNullable),
            ],
        );

        let scalar2 = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive::<i32>(1, Nullability::NonNullable),
                Scalar::utf8("test", Nullability::NonNullable),
            ],
        );

        let scalar3 = Scalar::struct_(
            dtype,
            vec![
                Scalar::primitive::<i32>(2, Nullability::NonNullable),
                Scalar::utf8("test", Nullability::NonNullable),
            ],
        );

        assert_eq!(scalar1.as_struct(), scalar2.as_struct());
        assert_ne!(scalar1.as_struct(), scalar3.as_struct());

        let mut hasher1 = DefaultHasher::new();
        scalar1.as_struct().hash(&mut hasher1);
        let mut hasher2 = DefaultHasher::new();
        scalar2.as_struct().hash(&mut hasher2);
        assert_eq!(hasher1.finish(), hasher2.finish());
    }

    #[test]
    fn test_struct_hash_ignores_nested_nullability() {
        let nullable_dtype = DType::Struct(
            StructFields::new(
                ["value"].into(),
                vec![DType::Primitive(I32, Nullability::Nullable)],
            ),
            Nullability::NonNullable,
        );
        let non_nullable_dtype = DType::Struct(
            StructFields::new(
                ["value"].into(),
                vec![DType::Primitive(I32, Nullability::NonNullable)],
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
    fn test_struct_partial_ord() {
        let (_, _, dtype) = setup_types();

        let scalar1 = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive::<i32>(1, Nullability::NonNullable),
                Scalar::utf8("a", Nullability::NonNullable),
            ],
        );

        let scalar2 = Scalar::struct_(
            dtype,
            vec![
                Scalar::primitive::<i32>(2, Nullability::NonNullable),
                Scalar::utf8("b", Nullability::NonNullable),
            ],
        );

        // Structs with same dtype can be compared
        assert!(scalar1.as_struct() < scalar2.as_struct());

        // Different struct types cannot be compared
        let other_dtype = DType::Struct(
            StructFields::new(
                ["c"].into(),
                vec![DType::Primitive(I32, Nullability::NonNullable)],
            ),
            Nullability::NonNullable,
        );
        let scalar3 = Scalar::struct_(
            other_dtype,
            vec![Scalar::primitive::<i32>(1, Nullability::NonNullable)],
        );

        assert_eq!(scalar1.as_struct().partial_cmp(&scalar3.as_struct()), None);
    }

    #[test]
    fn test_struct_try_new_non_struct_dtype() {
        let dtype = DType::Primitive(I32, Nullability::NonNullable);
        let value = ScalarValue::Primitive(PValue::I32(42));

        let result = StructScalar::try_new(&dtype, Some(&value));
        assert!(result.is_err());
    }

    #[test]
    fn test_struct_field_out_of_bounds() {
        let (_, _, dtype) = setup_types();
        let scalar = Scalar::struct_(
            dtype,
            vec![
                Scalar::primitive::<i32>(1, Nullability::NonNullable),
                Scalar::utf8("test", Nullability::NonNullable),
            ],
        );

        // Try to access field beyond bounds
        let field = scalar.as_struct().field_by_idx(10);
        assert!(field.is_none());
    }

    #[test]
    fn test_struct_cast_by_position_vs_by_name() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let src_dtype = DType::struct_(
            [
                ("a", DType::Primitive(I32, Nullability::NonNullable)),
                ("b", DType::Primitive(I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let src = Scalar::struct_(src_dtype, [Scalar::from(1_i32), Scalar::from(2_i32)]);

        // Reordered fields: ByPosition (default) keeps indices, ByName matches names.
        let swapped_dtype = DType::struct_(
            [
                ("b", DType::Primitive(I64, Nullability::NonNullable)),
                ("a", DType::Primitive(I64, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let pos_swapped = src.cast(&swapped_dtype)?;
        let pos_fields: Vec<_> = pos_swapped
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(pos_fields, vec![Scalar::from(1_i64), Scalar::from(2_i64)]);

        let named_swapped = src.cast_with_mode(&swapped_dtype, StructCastMode::ByName)?;
        let named_fields: Vec<_> = named_swapped
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(named_fields, vec![Scalar::from(2_i64), Scalar::from(1_i64)]);

        // ConstantArray and StructArray casts agree with ByName.
        let expected_arr = ConstantArray::new(named_swapped, 1).into_array();
        let const_cast = ConstantArray::new(src.clone(), 1)
            .into_array()
            .cast(swapped_dtype.clone())?;
        assert_arrays_eq!(const_cast, expected_arr, &mut ctx);
        let struct_cast = ConstantArray::new(src.clone(), 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(swapped_dtype)?;
        assert_arrays_eq!(struct_cast, expected_arr, &mut ctx);

        // Same-width rename: ByPosition renames in place, ByName drops old and fills new nulls.
        let renamed_dtype = DType::struct_(
            [
                ("x", DType::Primitive(I64, Nullability::Nullable)),
                ("y", DType::Primitive(I64, Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let pos_renamed: Vec<_> = src
            .cast(&renamed_dtype)?
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(
            pos_renamed,
            vec![
                Scalar::primitive(1_i64, Nullability::Nullable),
                Scalar::primitive(2_i64, Nullability::Nullable),
            ]
        );
        let named_renamed: Vec<_> = src
            .cast_with_mode(&renamed_dtype, StructCastMode::ByName)?
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(
            named_renamed,
            vec![
                Scalar::null(DType::Primitive(I64, Nullability::Nullable)),
                Scalar::null(DType::Primitive(I64, Nullability::Nullable)),
            ]
        );

        // Schema evolution (drop + reorder + add nullable) succeeds in ByName and fails in ByPosition.
        let evolved_dtype = DType::struct_(
            [
                ("b", DType::Primitive(I64, Nullability::NonNullable)),
                ("c", DType::Primitive(I32, Nullability::Nullable)),
                ("d", DType::Utf8(Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        assert!(src.cast(&evolved_dtype).is_err());
        let evolved = src.cast_with_mode(&evolved_dtype, StructCastMode::ByName)?;
        let evolved_fields: Vec<_> = evolved
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(
            evolved_fields,
            vec![
                Scalar::from(2_i64),
                Scalar::null(DType::Primitive(I32, Nullability::Nullable)),
                Scalar::null(DType::Utf8(Nullability::Nullable)),
            ]
        );

        // Adding a non-nullable field fails in ByName.
        let added_nonnull = DType::struct_(
            [
                ("a", DType::Primitive(I32, Nullability::NonNullable)),
                ("c", DType::Primitive(I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        assert!(
            src.cast_with_mode(&added_nonnull, StructCastMode::ByName)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_struct_cast_by_name_duplicate_field_names() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let dup_src_dtype = DType::Struct(
            StructFields::new(
                ["x", "x", "old"].into(),
                vec![
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::Nullable),
                ],
            ),
            Nullability::NonNullable,
        );
        let dup_dst_dtype = DType::Struct(
            StructFields::new(
                ["x", "x", "new"].into(),
                vec![
                    DType::Primitive(I64, Nullability::NonNullable),
                    DType::Primitive(I64, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::Nullable),
                ],
            ),
            Nullability::NonNullable,
        );
        let dup_src = Scalar::struct_(
            dup_src_dtype,
            [
                Scalar::from(1_i32),
                Scalar::from(2_i32),
                Scalar::null(DType::Primitive(I32, Nullability::Nullable)),
            ],
        );

        let dup_scalar = dup_src.cast_with_mode(&dup_dst_dtype, StructCastMode::ByName)?;
        let dup_fields: Vec<_> = dup_scalar
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(
            dup_fields,
            vec![
                Scalar::from(1_i64),
                Scalar::from(2_i64),
                Scalar::null(DType::Primitive(I32, Nullability::Nullable)),
            ]
        );

        let dup_arr = ConstantArray::new(dup_src.clone(), 1)
            .into_array()
            .execute::<Canonical>(&mut ctx)?
            .into_array()
            .cast(dup_dst_dtype)?;
        assert_arrays_eq!(
            dup_arr,
            ConstantArray::new(dup_scalar, 1).into_array(),
            &mut ctx
        );

        // An extra non-nullable occurrence of an existing name is an added field in ByName,
        // while ByPosition matches all 3 fields by index.
        let dup_extra_nonnull = DType::Struct(
            StructFields::new(
                ["x", "x", "x"].into(),
                vec![
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::Nullable),
                ],
            ),
            Nullability::NonNullable,
        );
        assert!(dup_src.cast(&dup_extra_nonnull).is_ok());

        let dup_extra_required = DType::Struct(
            StructFields::new(
                ["x", "x", "x"].into(),
                vec![
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::NonNullable),
                    DType::Primitive(I32, Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        );
        assert!(
            dup_src
                .cast_with_mode(&dup_extra_required, StructCastMode::ByName)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_struct_cast_modes_nested_containers_and_nulls() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();

        // Direct StructScalar::cast_with_mode on null to non-nullable returns Err instead of panicking.
        let nullable_src = Scalar::null(DType::struct_(
            [("a", DType::Primitive(I32, Nullability::NonNullable))],
            Nullability::Nullable,
        ));
        let non_nullable_dst = DType::struct_(
            [("a", DType::Primitive(I32, Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        assert!(
            nullable_src
                .as_struct()
                .cast_with_mode(&non_nullable_dst, StructCastMode::ByPosition)
                .is_err()
        );
        assert!(
            nullable_src
                .as_struct()
                .cast_with_mode(&non_nullable_dst, StructCastMode::ByName)
                .is_err()
        );

        // Null struct with mismatched field count fails in ByPosition, succeeds in ByName if nullable.
        let wider_nullable = DType::struct_(
            [
                ("a", DType::Primitive(I32, Nullability::NonNullable)),
                ("b", DType::Primitive(I32, Nullability::Nullable)),
            ],
            Nullability::Nullable,
        );
        assert!(nullable_src.cast(&wider_nullable).is_err());
        let null_by_name = nullable_src.cast_with_mode(&wider_nullable, StructCastMode::ByName)?;
        assert!(null_by_name.is_null());
        assert_eq!(null_by_name.dtype(), &wider_nullable);

        // Empty List<Struct> and empty Map<i32, Struct> reject added non-nullable fields in ByName.
        let elem_src = DType::struct_(
            [("a", DType::Primitive(I32, Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        let elem_dst_added_nonnull = DType::struct_(
            [
                ("a", DType::Primitive(I32, Nullability::NonNullable)),
                ("b", DType::Primitive(I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let list_dst = DType::List(
            Arc::new(elem_dst_added_nonnull.clone()),
            Nullability::NonNullable,
        );
        let empty_list = Scalar::list_empty(Arc::new(elem_src.clone()), Nullability::NonNullable);
        assert!(empty_list.cast(&list_dst).is_err());
        assert!(
            empty_list
                .cast_with_mode(&list_dst, StructCastMode::ByName)
                .is_err()
        );
        assert!(
            ConstantArray::new(empty_list, 1)
                .into_array()
                .cast(list_dst)
                .and_then(|a| a.execute::<Canonical>(&mut ctx))
                .is_err()
        );

        let map_dst = DType::map(
            DType::Primitive(I32, Nullability::NonNullable),
            elem_dst_added_nonnull,
            false,
            Nullability::NonNullable,
        )?;
        let map_src = DType::map(
            DType::Primitive(I32, Nullability::NonNullable),
            elem_src,
            false,
            Nullability::NonNullable,
        )?;
        let empty_map = Scalar::map(map_src, []);
        assert!(
            empty_map
                .cast_with_mode(&map_dst, StructCastMode::ByName)
                .is_err()
        );

        // Non-empty List<Struct> propagates the selected StructCastMode to elements.
        let list_src_elem = DType::struct_(
            [
                ("a", DType::Primitive(I32, Nullability::NonNullable)),
                ("b", DType::Primitive(I32, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let list_dst_elem = DType::struct_(
            [
                ("b", DType::Primitive(I64, Nullability::NonNullable)),
                ("a", DType::Primitive(I64, Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );
        let list_scalar = Scalar::list(
            Arc::new(list_src_elem.clone()),
            vec![Scalar::struct_(
                list_src_elem.clone(),
                [Scalar::from(10_i32), Scalar::from(20_i32)],
            )],
            Nullability::NonNullable,
        );
        let list_target = DType::List(Arc::new(list_dst_elem.clone()), Nullability::NonNullable);

        let pos_elem: Vec<_> = list_scalar
            .cast(&list_target)?
            .as_list()
            .element(0)
            .vortex_expect("element 0")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(pos_elem, vec![Scalar::from(10_i64), Scalar::from(20_i64)]);

        let named_elem: Vec<_> = list_scalar
            .cast_with_mode(&list_target, StructCastMode::ByName)?
            .as_list()
            .element(0)
            .vortex_expect("element 0")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(named_elem, vec![Scalar::from(20_i64), Scalar::from(10_i64)]);

        // Non-empty FixedSizeList<Struct>, Map<i32, Struct>, and nested Struct<Struct> propagate mode.
        let inner_scalar = Scalar::struct_(
            list_src_elem.clone(),
            [Scalar::from(10_i32), Scalar::from(20_i32)],
        );

        let fsl_scalar = Scalar::fixed_size_list(
            list_src_elem.clone(),
            vec![inner_scalar.clone()],
            Nullability::NonNullable,
        );
        let fsl_target =
            DType::FixedSizeList(Arc::new(list_dst_elem.clone()), 1, Nullability::NonNullable);
        let fsl_pos: Vec<_> = fsl_scalar
            .cast(&fsl_target)?
            .as_list()
            .element(0)
            .vortex_expect("fsl element 0")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(fsl_pos, vec![Scalar::from(10_i64), Scalar::from(20_i64)]);
        let fsl_named: Vec<_> = fsl_scalar
            .cast_with_mode(&fsl_target, StructCastMode::ByName)?
            .as_list()
            .element(0)
            .vortex_expect("fsl element 0")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(fsl_named, vec![Scalar::from(20_i64), Scalar::from(10_i64)]);

        let map_src_dtype = DType::map(
            DType::Primitive(I32, Nullability::NonNullable),
            list_src_elem.clone(),
            false,
            Nullability::NonNullable,
        )?;
        let map_dst_dtype = DType::map(
            DType::Primitive(I32, Nullability::NonNullable),
            list_dst_elem.clone(),
            false,
            Nullability::NonNullable,
        )?;
        let non_empty_map =
            Scalar::map(map_src_dtype, [(Scalar::from(1_i32), inner_scalar.clone())]);
        let map_pos: Vec<_> = non_empty_map
            .cast(&map_dst_dtype)?
            .as_map()
            .entry(0)
            .vortex_expect("map entry 0")
            .1
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(map_pos, vec![Scalar::from(10_i64), Scalar::from(20_i64)]);
        let map_named: Vec<_> = non_empty_map
            .cast_with_mode(&map_dst_dtype, StructCastMode::ByName)?
            .as_map()
            .entry(0)
            .vortex_expect("map entry 0")
            .1
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(map_named, vec![Scalar::from(20_i64), Scalar::from(10_i64)]);

        let outer_src = Scalar::struct_(
            DType::struct_([("inner", list_src_elem)], Nullability::NonNullable),
            [inner_scalar],
        );
        let outer_dst = DType::struct_([("inner", list_dst_elem)], Nullability::NonNullable);
        let nested_pos: Vec<_> = outer_src
            .cast(&outer_dst)?
            .as_struct()
            .field("inner")
            .vortex_expect("inner")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(nested_pos, vec![Scalar::from(10_i64), Scalar::from(20_i64)]);
        let nested_named: Vec<_> = outer_src
            .cast_with_mode(&outer_dst, StructCastMode::ByName)?
            .as_struct()
            .field("inner")
            .vortex_expect("inner")
            .as_struct()
            .fields_iter()
            .vortex_expect("non-null")
            .collect();
        assert_eq!(
            nested_named,
            vec![Scalar::from(20_i64), Scalar::from(10_i64)]
        );
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 50)]
    fn prop_constant_and_struct_array_cast_match_by_name(tc: TestCase) {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let name_pool = ["a", "b", "c", "d", "e"];
        let num_rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
        let num_src_fields = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));

        let mut src_names = Vec::with_capacity(num_src_fields);
        let mut src_columns = Vec::with_capacity(num_src_fields);
        for _ in 0..num_src_fields {
            let name = name_pool[tc.draw(gs::integers::<usize>().max_value(name_pool.len() - 1))];
            src_names.push(name);
            let nullable = tc.draw(gs::booleans());
            let col = if nullable {
                let vals = tc.draw(
                    gs::vecs(gs::optional(gs::integers::<i32>()))
                        .min_size(num_rows)
                        .max_size(num_rows),
                );
                PrimitiveArray::from_option_iter(vals).into_array()
            } else {
                let vals = tc.draw(
                    gs::vecs(gs::integers::<i32>())
                        .min_size(num_rows)
                        .max_size(num_rows),
                );
                PrimitiveArray::from_iter(vals).into_array()
            };
            src_columns.push(col);
        }

        let src_nullable = tc.draw(gs::booleans());
        let validity = if src_nullable {
            let valids = tc.draw(
                gs::vecs(gs::booleans())
                    .min_size(num_rows)
                    .max_size(num_rows),
            );
            Validity::from_iter(valids)
        } else {
            Validity::NonNullable
        };
        let struct_array = StructArray::try_new(
            FieldNames::from_iter(src_names.iter().copied()),
            src_columns,
            num_rows,
            validity,
        )
        .vortex_expect("valid struct array");

        // Build a target schema that permutes, drops, widens, and/or adds nullable fields.
        let num_dst_fields = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
        let mut dst_names = Vec::with_capacity(num_dst_fields);
        let mut dst_dtypes = Vec::with_capacity(num_dst_fields);
        let mut src_counts = HashMap::<&str, usize>::new();
        for name in &src_names {
            *src_counts.entry(name).or_default() += 1;
        }
        let mut used_counts = HashMap::<&str, usize>::new();
        for _ in 0..num_dst_fields {
            let name = name_pool[tc.draw(gs::integers::<usize>().max_value(name_pool.len() - 1))];
            let seen = used_counts.entry(name).or_default();
            let has_match = *seen < src_counts.get(name).copied().unwrap_or(0);
            *seen += 1;

            let ptype = if tc.draw(gs::booleans()) { I64 } else { I32 };
            let nullability = if !has_match {
                Nullability::Nullable
            } else {
                // Find the matching occurrence's nullability so the cast is valid.
                let mut occ = 0;
                let mut matched_nullable = false;
                for (idx, sname) in src_names.iter().enumerate() {
                    if *sname == name {
                        occ += 1;
                        if occ == *seen {
                            matched_nullable = struct_array
                                .dtype()
                                .as_struct_fields_opt()
                                .vortex_expect("struct")
                                .field_by_index(idx)
                                .vortex_expect("field")
                                .is_nullable();
                            break;
                        }
                    }
                }
                if matched_nullable || tc.draw(gs::booleans()) {
                    Nullability::Nullable
                } else {
                    Nullability::NonNullable
                }
            };
            dst_names.push(name);
            dst_dtypes.push(DType::Primitive(ptype, nullability));
        }

        let dst_nullability = if src_nullable || tc.draw(gs::booleans()) {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let target_dtype = DType::Struct(
            StructFields::new(FieldNames::from_iter(dst_names), dst_dtypes),
            dst_nullability,
        );

        let struct_array_ref = struct_array.into_array();
        let array_cast = struct_array_ref
            .clone()
            .cast(target_dtype.clone())
            .vortex_expect("array cast succeeds");
        for i in 0..num_rows {
            let row = struct_array_ref
                .execute_scalar(i, &mut ctx)
                .vortex_expect("row scalar");
            let const_cast = ConstantArray::new(row.clone(), 1)
                .into_array()
                .cast(target_dtype.clone())
                .vortex_expect("constant cast succeeds");
            let expected = ConstantArray::new(
                array_cast
                    .execute_scalar(i, &mut ctx)
                    .vortex_expect("expected row scalar"),
                1,
            )
            .into_array();
            assert_arrays_eq!(const_cast, expected, &mut ctx);
            assert_eq!(
                row.cast_with_mode(&target_dtype, StructCastMode::ByName)
                    .vortex_expect("scalar by-name cast succeeds"),
                expected
                    .execute_scalar(0, &mut ctx)
                    .vortex_expect("expected scalar")
            );
        }
    }

    #[test]
    fn test_struct_cast_extension_check_respects_mode() -> VortexResult<()> {
        static TEST_EXT_ID: CachedId = CachedId::new("test.ext");
        let ext_dtype = DType::Extension(ForeignExtDType::from_parts(
            *TEST_EXT_ID,
            vec![],
            DType::Primitive(I64, Nullability::NonNullable),
        )?);
        let src_null = Scalar::null(DType::struct_([("a", ext_dtype)], Nullability::Nullable));
        let target = DType::struct_(
            [("x", DType::Primitive(I64, Nullability::Nullable))],
            Nullability::Nullable,
        );

        // ByPosition pairs field 0 (extension -> i64), which violates extension cast rules.
        assert!(src_null.cast(&target).is_err());
        assert!(
            src_null
                .as_struct()
                .cast_with_mode(&target, StructCastMode::ByPosition)
                .is_err()
        );

        // ByName drops "a" and adds nullable "x", so no extension value is reinterpreted.
        let cast_named = src_null.cast_with_mode(&target, StructCastMode::ByName)?;
        assert!(cast_named.is_null());
        assert_eq!(cast_named.dtype(), &target);
        Ok(())
    }
}
