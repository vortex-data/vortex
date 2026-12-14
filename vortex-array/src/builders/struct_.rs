// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;

use itertools::Itertools;
use vortex_buffer::BufferAllocatorRef;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Struct;
use crate::arrays::StructArray;
use crate::arrays::struct_::StructArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::ChildBuilder;
use crate::builders::DEFAULT_BUILDER_CAPACITY;
use crate::builders::ValidityBuilder;
use crate::canonical::Canonical;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::StructFields;
use crate::scalar::Scalar;
use crate::scalar::StructScalar;

/// The builder for building a [`StructArray`].
pub struct StructBuilder {
    dtype: DType,
    builders: Vec<ChildBuilder>,
    nulls: ValidityBuilder,
}

impl StructBuilder {
    /// Creates a new `StructBuilder` with a capacity of [`DEFAULT_BUILDER_CAPACITY`].
    #[deprecated(note = "use `new_in` with an explicit allocator")]
    pub fn new(struct_dtype: StructFields, nullability: Nullability) -> Self {
        Self::new_in(struct_dtype, nullability, BufferAllocatorRef::static_ref())
    }

    /// Creates a new `StructBuilder` with the default capacity using `allocator`.
    pub fn new_in(
        struct_dtype: StructFields,
        nullability: Nullability,
        allocator: &BufferAllocatorRef,
    ) -> Self {
        Self::with_capacity_in(
            struct_dtype,
            nullability,
            DEFAULT_BUILDER_CAPACITY,
            allocator,
        )
    }

    /// Creates a new `StructBuilder` with the given `capacity`.
    #[deprecated(note = "use `with_capacity_in` with an explicit allocator")]
    pub fn with_capacity(
        struct_dtype: StructFields,
        nullability: Nullability,
        capacity: usize,
    ) -> Self {
        Self::with_capacity_in(
            struct_dtype,
            nullability,
            capacity,
            BufferAllocatorRef::static_ref(),
        )
    }

    /// Creates a new `StructBuilder` with `capacity` using `allocator`.
    pub fn with_capacity_in(
        struct_dtype: StructFields,
        nullability: Nullability,
        capacity: usize,
        allocator: &BufferAllocatorRef,
    ) -> Self {
        let builders = struct_dtype
            .fields()
            .map(|dt| ChildBuilder::with_capacity(&dt, capacity, allocator))
            .collect();

        Self {
            builders,
            nulls: ValidityBuilder::new(capacity, allocator),
            dtype: DType::Struct(struct_dtype, nullability),
        }
    }

    /// Appends a struct `value` to the builder.
    pub fn append_value(&mut self, struct_scalar: StructScalar) -> VortexResult<()> {
        if !self.dtype.is_nullable() && struct_scalar.is_null() {
            vortex_bail!("Tried to append a null `StructScalar` to a non-nullable struct builder",);
        }

        if struct_scalar.struct_fields() != self.struct_fields() {
            vortex_bail!(
                "Tried to append a `StructScalar` with fields {} to a \
                    struct builder with fields {}",
                struct_scalar.struct_fields(),
                self.struct_fields()
            );
        }

        if let Some(fields) = struct_scalar.fields_iter() {
            for (builder, field) in self.builders.iter_mut().zip_eq(fields) {
                builder.append_scalar(&field)?;
            }
            self.nulls.append_non_null();
        } else {
            self.append_null()
        }

        Ok(())
    }

    /// Finishes the builder directly into a [`StructArray`].
    pub fn finish_into_struct(&mut self) -> StructArray {
        let len = self.len();
        let fields = self
            .builders
            .iter_mut()
            .map(|builder| builder.finish())
            .collect::<Vec<_>>();

        for (index, field) in fields.iter().enumerate() {
            assert_eq!(
                field.len(),
                len,
                "Field {index} does not have expected length {len}"
            );
        }

        let validity = self.nulls.finish_with_nullability(self.dtype.nullability());

        // SAFETY: each field is finished by the child builder this builder made for that field of
        // the struct dtype, so the fields match the dtype in order, and the assert above pairs
        // every one of them with the `len` rows the validity covers.
        unsafe { StructArray::new_unchecked(fields, self.struct_fields().clone(), len, validity) }
    }

    /// The [`StructFields`] of this struct builder.
    pub fn struct_fields(&self) -> &StructFields {
        let DType::Struct(struct_fields, _) = &self.dtype else {
            vortex_panic!("`StructBuilder` somehow had dtype {}", self.dtype);
        };

        struct_fields
    }

    /// Appends the values of a canonical [`StructArray`] to the builder, recursing into each
    /// field's builder.
    pub(crate) fn append_struct_array(
        &mut self,
        array: ArrayView<'_, Struct>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        for (field, builder) in array
            .iter_unmasked_fields()
            .zip_eq(self.builders.iter_mut())
        {
            builder.append_array(field, ctx)?;
        }

        self.nulls.append_validity(array.validity()?, array.len());
        Ok(())
    }
}

impl ArrayBuilder for StructBuilder {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn len(&self) -> usize {
        self.nulls.len()
    }

    fn append_zeros(&mut self, n: usize) {
        self.builders
            .iter_mut()
            .for_each(|builder| builder.append_zeros(n));
        self.nulls.append_n_non_nulls(n);
    }

    unsafe fn append_nulls_unchecked(&mut self, n: usize) {
        self.builders
            .iter_mut()
            // We push zero values into our children when appending a null in case the children are
            // themselves non-nullable.
            .for_each(|builder| builder.append_defaults(n));
        self.nulls.append_n_nulls(n);
    }

    /// A non-nullable default struct holds a default value in every field, matching
    /// [`Scalar::default_value`], so nullable fields default to null rather than to zero.
    fn append_defaults(&mut self, n: usize) {
        if self.dtype.is_nullable() {
            self.append_nulls(n);
        } else {
            self.builders
                .iter_mut()
                .for_each(|builder| builder.append_defaults(n));
            self.nulls.append_n_non_nulls(n);
        }
    }

    fn append_scalar(&mut self, scalar: &Scalar) -> VortexResult<()> {
        vortex_ensure_eq!(
            scalar.dtype(),
            self.dtype(),
            "StructBuilder received a scalar with the wrong dtype"
        );

        self.append_value(scalar.as_struct())
    }

    fn reserve_chunks(&mut self, additional: usize) {
        self.builders.iter_mut().for_each(|builder| {
            builder.reserve_chunks(additional);
        });
        self.nulls.reserve_runs(additional);
    }

    fn reserve_exact(&mut self, capacity: usize) {
        self.builders.iter_mut().for_each(|builder| {
            builder.reserve_exact(capacity);
        });
        self.nulls.reserve_exact(capacity);
    }

    fn finish(&mut self) -> ArrayRef {
        self.finish_into_struct().into_array()
    }

    fn finish_into_canonical(&mut self, _ctx: &mut ExecutionCtx) -> Canonical {
        Canonical::Struct(self.finish_into_struct())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::BufferAllocatorRef;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VarBinArray;
    use crate::assert_arrays_eq;
    use crate::builders::ArrayBuilder;
    use crate::builders::struct_::StructArray;
    use crate::builders::struct_::StructBuilder;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType::I32;
    use crate::dtype::StructFields;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_struct_builder() {
        let sdt = StructFields::new(["a", "b"].into(), vec![I32.into(), I32.into()]);
        let dtype = DType::Struct(sdt.clone(), Nullability::NonNullable);
        let mut builder = StructBuilder::with_capacity_in(
            sdt,
            Nullability::NonNullable,
            0,
            BufferAllocatorRef::static_ref(),
        );

        builder
            .append_value(Scalar::struct_(dtype.clone(), vec![1.into(), 2.into()]).as_struct())
            .unwrap();

        let struct_ = builder.finish();
        assert_eq!(struct_.len(), 1);
        assert_eq!(struct_.dtype(), &dtype);
        assert_eq!(
            struct_
                .execute_scalar(0, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::struct_(dtype, vec![1i32.into(), 2i32.into()])
        );
    }

    #[test]
    fn test_append_nullable_struct() {
        let sdt = StructFields::new(["a", "b"].into(), vec![I32.into(), I32.into()]);
        let dtype = DType::Struct(sdt.clone(), Nullability::Nullable);
        let mut builder = StructBuilder::with_capacity_in(
            sdt,
            Nullability::Nullable,
            0,
            BufferAllocatorRef::static_ref(),
        );

        builder
            .append_value(Scalar::struct_(dtype.clone(), vec![1.into(), 2.into()]).as_struct())
            .unwrap();

        builder.append_nulls(2);

        let struct_ = builder.finish();
        assert_eq!(struct_.len(), 3);
        assert_eq!(struct_.dtype(), &dtype);
        assert_eq!(
            struct_
                .valid_count(&mut SESSION.create_execution_ctx())
                .unwrap(),
            1
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            struct_.execute_scalar(0, &mut ctx).unwrap(),
            Scalar::struct_(dtype.clone(), vec![1i32.into(), 2i32.into()])
        );
        assert_eq!(
            struct_.execute_scalar(1, &mut ctx).unwrap(),
            Scalar::null(dtype.clone())
        );
        assert_eq!(
            struct_.execute_scalar(2, &mut ctx).unwrap(),
            Scalar::null(dtype)
        );
    }

    #[test]
    fn test_append_scalar() {
        let mut ctx = SESSION.create_execution_ctx();
        use crate::scalar::Scalar;

        let dtype = DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(I32, Nullability::Nullable)),
                ("b", DType::Utf8(Nullability::Nullable)),
            ]),
            Nullability::Nullable,
        );

        let struct_fields = match &dtype {
            DType::Struct(fields, _) => fields.clone(),
            _ => panic!("Expected struct dtype"),
        };
        let mut builder = StructBuilder::new_in(
            struct_fields,
            Nullability::Nullable,
            BufferAllocatorRef::static_ref(),
        );

        // Test appending a valid struct value.
        let struct_scalar1 = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive(42i32, Nullability::Nullable),
                Scalar::utf8("hello", Nullability::Nullable),
            ],
        );
        builder.append_scalar(&struct_scalar1).unwrap();

        // Test appending another struct value.
        let struct_scalar2 = Scalar::struct_(
            dtype.clone(),
            vec![
                Scalar::primitive(84i32, Nullability::Nullable),
                Scalar::utf8("world", Nullability::Nullable),
            ],
        );
        builder.append_scalar(&struct_scalar2).unwrap();

        // Test appending null value.
        let null_scalar = Scalar::null(dtype.clone());
        builder.append_scalar(&null_scalar).unwrap();

        let array = builder.finish_into_struct();

        let expected = StructArray::try_from_iter_with_validity(
            [
                (
                    "a",
                    PrimitiveArray::from_option_iter([Some(42i32), Some(84), Some(123)])
                        .into_array(),
                ),
                (
                    "b",
                    <VarBinArray as FromIterator<_>>::from_iter([
                        Some("hello"),
                        Some("world"),
                        Some("x"),
                    ])
                    .into_array(),
                ),
            ],
            Validity::from_iter([true, true, false]),
        )
        .unwrap();
        assert_arrays_eq!(&array, &expected, &mut ctx);

        // Test wrong dtype error.
        let struct_fields = match &dtype {
            DType::Struct(fields, _) => fields.clone(),
            _ => panic!("Expected struct dtype"),
        };
        let mut builder = StructBuilder::new_in(
            struct_fields,
            Nullability::NonNullable,
            BufferAllocatorRef::static_ref(),
        );
        let wrong_scalar = Scalar::from(42i32);
        assert!(builder.append_scalar(&wrong_scalar).is_err());
    }

    #[test]
    fn finish_with_null_child_after_mixed_appends() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let source = StructArray::from_fields(&[
            ("a", NullArray::new(1).into_array()),
            ("b", PrimitiveArray::from_iter([7i32]).into_array()),
        ])?;

        let mut builder = StructBuilder::new_in(
            source.dtype().as_struct_fields().clone(),
            Nullability::NonNullable,
            BufferAllocatorRef::static_ref(),
        );
        builder.append_scalar(&Scalar::default_value(builder.dtype()))?;
        source
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;

        let finished = builder.finish_into_struct();
        let expected = StructArray::from_fields(&[
            ("a", NullArray::new(2).into_array()),
            ("b", PrimitiveArray::from_iter([0i32, 7]).into_array()),
        ])?;
        assert_arrays_eq!(&finished, &expected, &mut ctx);
        Ok(())
    }
}
