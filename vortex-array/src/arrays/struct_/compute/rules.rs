// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::Slice;
use crate::arrays::Struct;
use crate::arrays::StructArray;
use crate::arrays::dict::TakeReduceAdaptor;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::arrays::struct_::StructArrayExt;
use crate::arrays::struct_::compute::cast::struct_cast_fields;
use crate::builtins::ArrayBuiltins;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::has_nullable_cast;
use crate::scalar_fn::builtin::get_item::GetItem;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;
use crate::validity::Validity;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, Struct, const { &StructCastRule });
    kernels.register_reduce_parent_rule(GetItem, Struct, const { &StructGetItemRule });
    kernels.register_reduce_parent_rule(MaskFn, Struct, const { &MaskReduceAdaptor(Struct) });
    kernels.register_reduce_parent_rule(Slice, Struct, const { &SliceReduceAdaptor(Struct) });
    kernels.register_reduce_parent_rule(Dict, Struct, const { &TakeReduceAdaptor(Struct) });
    kernels.register_execute_parent_kernel(Dict.id(), Struct, TakeReduceAdaptor(Struct));
}

/// Casts a struct by casting its fields, when the cast only changes what the validity can hold.
#[derive(Debug)]
struct StructCastRule;

impl ArrayParentReduceRule<Struct> for StructCastRule {
    type Parent = ExactScalarFn<Cast>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Struct>,
        parent: ScalarFnArrayView<'_, Cast>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.dtype() == parent.options {
            return Ok(Some(array.array().clone()));
        }

        reduce_struct_cast(array, parent)
    }
}

fn reduce_struct_cast(
    array: ArrayView<'_, Struct>,
    parent: ScalarFnArrayView<'_, Cast>,
) -> VortexResult<Option<ArrayRef>> {
    let Some(target_fields) = parent.options.as_struct_fields_opt() else {
        return Ok(None);
    };

    let Some(validity) = array
        .validity()?
        .trivially_cast_nullability(parent.options.nullability(), array.len())?
    else {
        return Ok(None);
    };

    let new_fields = struct_cast_fields(array, target_fields)?;

    Ok(Some(
        unsafe {
            StructArray::new_unchecked(new_fields, target_fields.clone(), array.len(), validity)
        }
        .into_array(),
    ))
}

/// Rule to flatten get_item from struct by field name
#[derive(Debug)]
pub(crate) struct StructGetItemRule;

impl ArrayParentReduceRule<Struct> for StructGetItemRule {
    type Parent = ExactScalarFn<GetItem>;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Struct>,
        parent: ScalarFnArrayView<'_, GetItem>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let field_name = parent.options;
        let field = child
            .unmasked_field_by_name_opt(field_name)
            .ok_or_else(|| {
                vortex_err!(
                    "Field '{}' missing from struct array {}",
                    field_name,
                    child.struct_fields().names()
                )
            })?;

        match child.validity()? {
            Validity::NonNullable => {
                // If the struct is non-nullable, the field's validity is unchanged
                Ok(Some(field.clone()))
            }
            Validity::AllValid => {
                // If struct is nullable, field must also be nullable. Union and variant fields
                // have no cast, so mask them with the all-valid validity instead.
                if has_nullable_cast(field.dtype()) {
                    field.clone().cast(field.dtype().as_nullable()).map(Some)
                } else {
                    field
                        .clone()
                        .mask(ConstantArray::new(true, field.len()).into_array())
                        .map(Some)
                }
            }
            Validity::AllInvalid => {
                // If everything is invalid, the field is also all invalid
                Ok(Some(
                    ConstantArray::new(Scalar::null(field.dtype().as_nullable()), field.len())
                        .into_array(),
                ))
            }
            Validity::Array(mask) => {
                // If the validity is an array, we need to combine it with the field's validity
                field.clone().mask(mask).map(Some)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::Struct;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::struct_::StructArrayExt;
    use crate::arrays::struct_::compute::rules::ConstantArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::executor::VortexSessionExecute;
    use crate::optimizer::ArrayOptimizer;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar::Scalar;
    use crate::validity::Validity;
    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_struct_cast_field_reorder() {
        let mut ctx = SESSION.create_execution_ctx();
        // Source: {a, b}, Target: {c, b, a} - reordered + new null field
        let source = StructArray::try_new(
            FieldNames::from(["a", "b"]),
            vec![
                VarBinViewArray::from_iter_str(["A"]).into_array(),
                VarBinViewArray::from_iter_str(["B"]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )
        .unwrap();

        let utf8_null = DType::Utf8(Nullability::Nullable);
        let target = DType::Struct(
            StructFields::new(
                FieldNames::from(["c", "b", "a"]),
                vec![utf8_null.clone(); 3],
            ),
            Nullability::NonNullable,
        );

        // Use `ArrayBuiltins::cast` which goes through the optimizer and applies
        // `StructCastPushDownRule`.
        let result = source
            .into_array()
            .cast(target)
            .unwrap()
            .execute::<StructArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(
            result.unmasked_field_by_name("a").unwrap(),
            VarBinViewArray::from_iter_nullable_str([Some("A")]),
            &mut ctx
        );
        assert_arrays_eq!(
            result.unmasked_field_by_name("b").unwrap(),
            VarBinViewArray::from_iter_nullable_str([Some("B")]),
            &mut ctx
        );
        assert_arrays_eq!(
            result.unmasked_field_by_name("c").unwrap(),
            ConstantArray::new(Scalar::null(utf8_null), 1),
            &mut ctx
        );
    }

    #[test]
    fn struct_cast_is_not_static_parent_rule() {
        let source = StructArray::try_new(
            FieldNames::from(["a", "b"]),
            vec![
                VarBinViewArray::from_iter_str(["A"]).into_array(),
                VarBinViewArray::from_iter_str(["B"]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )
        .unwrap()
        .into_array();

        let utf8_null = DType::Utf8(Nullability::Nullable);
        let target = DType::Struct(
            StructFields::new(FieldNames::from(["c", "b", "a"]), vec![utf8_null; 3]),
            Nullability::NonNullable,
        );

        // Without the session-registered rule the cast stays a scalar function.
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let cast = source.cast(target).unwrap();
        let optimized = cast.optimize_ctx(&session).unwrap();
        assert!(optimized.is::<ScalarFn>());
    }

    #[test]
    fn empty_kernel_session_disables_struct_cast_reduction() {
        let source = StructArray::try_new(
            FieldNames::from(["a", "b"]),
            vec![
                VarBinViewArray::from_iter_str(["A"]).into_array(),
                VarBinViewArray::from_iter_str(["B"]).into_array(),
            ],
            1,
            Validity::NonNullable,
        )
        .unwrap()
        .into_array();

        let utf8_null = DType::Utf8(Nullability::Nullable);
        let target = DType::Struct(
            StructFields::new(FieldNames::from(["c", "b", "a"]), vec![utf8_null; 3]),
            Nullability::NonNullable,
        );

        let cast = source.cast(target).unwrap();
        assert!(cast.optimize_ctx(&SESSION).unwrap().is::<Struct>());
        let session = VortexSession::empty().with_some(KernelSession::empty());

        let optimized = cast.optimize_ctx(&session).unwrap();
        assert!(optimized.is::<ScalarFn>());
    }

    /// Regression test: casting a struct to a non-struct DType must not panic. Previously,
    /// the Struct/Cast reduce-parent rewrite called `as_struct_fields()` which panics on
    /// non-struct types.
    #[test]
    fn cast_struct_to_non_struct_does_not_panic() {
        let source = StructArray::try_new(
            FieldNames::from(["x"]),
            vec![buffer![1i32, 2, 3].into_array()],
            3,
            Validity::NonNullable,
        )
        .unwrap();

        // Casting a struct to a primitive type should not panic. Before the fix,
        // the reduce-parent rewrite would panic via `as_struct_fields()` on the non-struct target.
        let result = source
            .into_array()
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))
            .and_then(|arr| arr.optimize_ctx(&SESSION));

        // Whether this errors or succeeds depends on execution, but the key invariant is that the
        // optimizer rule does not panic.
        if let Ok(arr) = &result {
            assert_eq!(
                arr.dtype(),
                &DType::Primitive(PType::I32, Nullability::NonNullable)
            );
        }
    }

    #[test]
    fn cast_struct_drop_field() {
        let mut ctx = SESSION.create_execution_ctx();
        // Casting to a struct with a subset of fields should succeed.
        let source = StructArray::try_new(
            FieldNames::from(["a", "b", "c"]),
            vec![
                buffer![1i32, 2, 3].into_array(),
                buffer![10i64, 20, 30].into_array(),
                buffer![100u8, 200, 255].into_array(),
            ],
            3,
            Validity::NonNullable,
        )
        .unwrap();

        let target = DType::Struct(
            StructFields::new(
                FieldNames::from(["a", "c"]),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::U8, Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        );

        let result = source
            .into_array()
            .cast(target)
            .unwrap()
            .execute::<StructArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_eq!(result.iter_unmasked_fields().len(), 2);
        assert_arrays_eq!(
            result.unmasked_field_by_name("a").unwrap(),
            buffer![1i32, 2, 3].into_array(),
            &mut ctx
        );
        assert_arrays_eq!(
            result.unmasked_field_by_name("c").unwrap(),
            buffer![100u8, 200, 255].into_array(),
            &mut ctx
        );
    }

    #[test]
    fn cast_struct_field_type_widening() {
        let mut ctx = SESSION.create_execution_ctx();
        // Casting struct fields to wider types (i32 -> i64).
        let source = StructArray::try_new(
            FieldNames::from(["val"]),
            vec![buffer![1i32, 2, 3].into_array()],
            3,
            Validity::NonNullable,
        )
        .unwrap();

        let target = DType::Struct(
            StructFields::new(
                FieldNames::from(["val"]),
                vec![DType::Primitive(PType::I64, Nullability::NonNullable)],
            ),
            Nullability::NonNullable,
        );

        let result = source
            .into_array()
            .cast(target)
            .unwrap()
            .execute::<StructArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_eq!(
            result.unmasked_field_by_name("val").unwrap().dtype(),
            &DType::Primitive(PType::I64, Nullability::NonNullable)
        );
        assert_arrays_eq!(
            result.unmasked_field_by_name("val").unwrap(),
            buffer![1i64, 2, 3].into_array(),
            &mut ctx
        );
    }

    #[test]
    fn cast_struct_add_non_nullable_field_fails() {
        // Adding a non-nullable field via cast should fail.
        let source = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![buffer![1i32].into_array()],
            1,
            Validity::NonNullable,
        )
        .unwrap();

        let target = DType::Struct(
            StructFields::new(
                FieldNames::from(["a", "b"]),
                vec![
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                ],
            ),
            Nullability::NonNullable,
        );

        let arr = source
            .into_array()
            .cast(target)
            .and_then(|arr| arr.optimize_ctx(&SESSION));
        assert!(arr.is_err());
    }
}
