// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayDataRef;
use crate::arrays::ConstantArray;
use crate::arrays::Struct;
use crate::arrays::StructArray;
use crate::arrays::nested_cast::cast_valid_rows;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::arrays::struct_::StructArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::StructFields;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar::Scalar;
use crate::scalar::map_struct_cast_fields;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::cast_supported;
use crate::scalar_fn::builtin::cast::cast_target;
use crate::validity::Validity;

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Cast.id(), Struct, StructCastKernel);
}

/// Executes [`Cast`] on [`Struct`] arrays by matching target fields by name and casting outer
/// nullability.
#[derive(Debug)]
struct StructCastKernel;

impl ExecuteParentKernel<Struct> for StructCastKernel {
    type Parent = ExactScalarFn<Cast>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Struct>,
        parent: ScalarFnArrayView<'_, Cast>,
        _child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = parent.options;
        if array.dtype() == parent.options {
            return Ok(Some(array.array().clone()));
        }

        struct_cast(array, dtype, ctx)
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        let (Some(target), [source]) = (cast_target(parent), children) else {
            return false;
        };

        // NB: Unwrap both struct dtypes before checking equality. Support declarations are queried
        // without a child-encoding filter, so returning early on `source == target` before this
        // guard would claim identity casts for every dtype, not only structs.
        let (Some(source), Some(target)) =
            (source.as_struct_fields_opt(), target.as_struct_fields_opt())
        else {
            return false;
        };

        // Identical fields only change outer nullability, which `struct_cast` always handles
        // without recursing into field casts.
        if source == target {
            return true;
        }

        map_struct_cast_fields(source, target)
            .into_iter()
            .zip(target.fields())
            .all(|(index, target)| match index {
                None => target.is_nullable(),
                Some(index) => source
                    .field_by_index(index)
                    .is_some_and(|source| cast_supported(supports, &source, &target)),
            })
    }
}

pub(crate) fn struct_cast(
    array: ArrayView<Struct>,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(target_sdtype) = dtype.as_struct_fields_opt() else {
        return Ok(None);
    };

    let validity = array
        .validity()?
        .cast_nullability(dtype.nullability(), array.len(), ctx)?;
    let visible = validity.execute_mask(array.len(), ctx)?;
    struct_cast_fields(array, target_sdtype, validity, Some((&visible, ctx)))
}

/// Reduction can reorder fields, add typed nulls and widen outer field nullability. Leave
/// conversions that need to see values on the parent until execution can check every field.
pub(super) fn struct_cast_fields(
    array: ArrayView<Struct>,
    target_type: &StructFields,
    validity: Validity,
    mut execution: Option<(&Mask, &mut ExecutionCtx)>,
) -> VortexResult<Option<ArrayRef>> {
    let mut fields = Vec::with_capacity(target_type.nfields());
    let indices = map_struct_cast_fields(array.struct_fields(), target_type);
    for (index, target) in indices.into_iter().zip(target_type.fields()) {
        let Some(index) = index else {
            vortex_ensure!(
                target.is_nullable(),
                "CAST for struct only supports added nullable fields"
            );
            fields.push(ConstantArray::new(Scalar::null(target), array.len()).into_array());
            continue;
        };

        let field = array.unmasked_field(index);
        if field.dtype() == &target {
            fields.push(field.clone());
        } else if let Some((visible, ctx)) = execution.as_mut() {
            fields.push(cast_valid_rows(field, &target, visible, ctx)?);
        } else if validity.definitely_no_nulls() && field.dtype().as_nullable() == target {
            fields.push(field.cast(target)?);
        } else {
            return Ok(None);
        }
    }

    let result =
        StructArray::try_new_with_dtype(fields, target_type.clone(), array.len(), validity)?;
    Ok(Some(result.into_array()))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::ExecutionCtx;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinArray;
    use crate::arrays::struct_::StructArrayExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::dtype::StructFields;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::ExecuteParentFn;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar::Scalar;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::cast::Cast;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn null_struct_cast_execute_parent(
        child: &ArrayRef,
        parent: &ArrayRef,
        _child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(target_fields) = parent.dtype().as_struct_fields_opt() else {
            return Ok(None);
        };
        let fields: Vec<ArrayRef> = target_fields
            .fields()
            .map(|dtype| ConstantArray::new(Scalar::null(dtype), child.len()).into_array())
            .collect();

        StructArray::try_new(
            target_fields.names().clone(),
            fields,
            child.len(),
            Validity::from(parent.dtype().nullability()),
        )
        .map(|array| Some(array.into_array()))
    }

    #[rstest]
    #[case(create_test_struct(false))]
    #[case(create_test_struct(true))]
    #[case(create_nested_struct())]
    #[case(create_simple_struct())]
    fn test_cast_struct_conformance(#[case] array: StructArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn struct_cast_execute_parent_uses_session_plugin() -> VortexResult<()> {
        let source = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![VarBinArray::from_vec(vec!["A"], DType::Utf8(Nullability::Nullable)).into_array()],
            1,
            Validity::NonNullable,
        )?
        .into_array();
        let child_id = source.encoding_id();

        let utf8_null = DType::Utf8(Nullability::Nullable);
        let target = DType::Struct(
            StructFields::new(FieldNames::from(["a"]), vec![utf8_null.clone()]),
            Nullability::Nullable,
        );

        let cast = Cast::try_new(source, target.clone())?.into_array();
        let parent_id = cast.encoding_id();
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let kernels = session.kernels();
        kernels.register_execute_parent(
            parent_id,
            child_id,
            &[null_struct_cast_execute_parent as ExecuteParentFn],
        );
        let mut ctx = session.create_execution_ctx();

        let result = cast.execute::<StructArray>(&mut ctx)?;

        assert_eq!(result.dtype(), &target);
        assert_arrays_eq!(
            result.unmasked_field_by_name("a")?,
            ConstantArray::new(Scalar::null(utf8_null), 1),
            &mut ctx
        );
        Ok(())
    }

    fn create_test_struct(nullable: bool) -> StructArray {
        let names = FieldNames::from(["a", "b"]);

        let a = buffer![1i32, 2, 3].into_array();
        let b = VarBinArray::from_iter(
            vec![Some("x"), None, Some("z")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        StructArray::try_new(
            names,
            vec![a, b],
            3,
            if nullable {
                Validity::AllValid
            } else {
                Validity::NonNullable
            },
        )
        .unwrap()
    }

    fn create_nested_struct() -> StructArray {
        // Create inner struct
        let inner_names = FieldNames::from(["x", "y"]);

        let x = buffer![1.0f32, 2.0, 3.0].into_array();
        let y = buffer![4.0f32, 5.0, 6.0].into_array();
        let inner_struct = StructArray::try_new(inner_names, vec![x, y], 3, Validity::NonNullable)
            .unwrap()
            .into_array();

        // Create outer struct with inner struct as a field
        let outer_names: FieldNames = ["id", "point"].into();
        // Outer struct would have fields: id (I64) and point (inner struct)

        let ids = buffer![100i64, 200, 300].into_array();

        StructArray::try_new(
            outer_names,
            vec![ids, inner_struct],
            3,
            Validity::NonNullable,
        )
        .unwrap()
    }

    fn create_simple_struct() -> StructArray {
        let names = FieldNames::from(["value"]);
        // Simple struct with a single U8 field

        let values = buffer![42u8].into_array();

        StructArray::try_new(names, vec![values], 1, Validity::NonNullable).unwrap()
    }

    #[test]
    fn projection_checks_siblings_only_in_valid_structs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let target = DType::struct_(
            [
                ("a", DType::from(PType::I64)),
                ("b", DType::from(PType::I8)),
            ],
            Nullability::Nullable,
        );
        let project = |validity| {
            StructArray::try_from_iter_with_validity(
                [("a", buffer![1i32, 2]), ("b", buffer![1000i32, 3])],
                validity,
            )?
            .into_array()
            .cast(target.clone())?
            .get_item("a")
        };

        let visible = project(Validity::AllValid)?;
        assert!(visible.execute::<Canonical>(&mut ctx).is_err());
        assert_arrays_eq!(
            project(Validity::from_iter([false, true]))?,
            PrimitiveArray::from_option_iter([None, Some(2i64)]),
            &mut ctx
        );
        assert_arrays_eq!(
            project(Validity::AllInvalid)?,
            PrimitiveArray::from_option_iter([None::<i64>, None]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn duplicate_fields_use_the_same_occurrence_for_support_and_execution() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let source = StructArray::try_new(
            ["x", "x"].into(),
            vec![
                buffer![7i32].into_array(),
                VarBinArray::from_vec(vec!["s"], DType::Utf8(Nullability::NonNullable))
                    .into_array(),
            ],
            1,
            Validity::NonNullable,
        )?
        .into_array();
        let target = DType::struct_(
            [
                ("x", DType::from(PType::I64)),
                ("x", DType::Utf8(Nullability::NonNullable)),
                ("x", DType::Bool(Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let kernels = SESSION.kernels();
        let inputs = std::slice::from_ref(source.dtype());
        assert!(kernels.supports(&Cast.bind(target.clone()), inputs));
        let expected = Scalar::struct_(
            target.clone(),
            [
                Scalar::from(7i64),
                Scalar::utf8("s", Nullability::NonNullable),
                Scalar::null(DType::Bool(Nullability::Nullable)),
            ],
        );
        assert_arrays_eq!(
            source.cast(target)?,
            ConstantArray::new(expected, 1),
            &mut ctx
        );

        let required = DType::struct_(
            [
                ("x", DType::from(PType::I64)),
                ("x", DType::Utf8(Nullability::NonNullable)),
                ("x", DType::from(PType::I32)),
            ],
            Nullability::NonNullable,
        );
        assert!(!kernels.supports(&Cast.bind(required.clone()), inputs));
        let empty = Canonical::try_empty(source.dtype())?.into_array();
        assert!(
            empty
                .cast(required)
                .and_then(|cast| cast.execute::<Canonical>(&mut ctx))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn cast_nullable_all_invalid() {
        let empty_struct = StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::new::<i32>(buffer![], Validity::AllInvalid).into_array()],
            0,
            Validity::AllInvalid,
        )
        .unwrap()
        .into_array();

        let target_dtype = DType::struct_(
            [("a", DType::Primitive(PType::I32, Nullability::NonNullable))],
            Nullability::NonNullable,
        );

        let result = empty_struct
            .cast(target_dtype.clone())
            .unwrap()
            .assert_not_null()
            .unwrap();
        assert_eq!(result.dtype(), &target_dtype);
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn cast_duplicate_field_names_to_nullable() {
        let names = FieldNames::from(["a", "a"]);
        let field1 = buffer![1i32, 2, 3].into_array();
        let field2 = buffer![10i64, 20, 30].into_array();

        let struct_array =
            StructArray::try_new(names, vec![field1, field2], 3, Validity::NonNullable).unwrap();

        let target_dtype = struct_array.dtype().as_nullable();

        let cast = struct_array
            .into_array()
            .cast(target_dtype.clone())
            .unwrap();
        assert_eq!(cast.dtype(), &target_dtype);
        assert_eq!(cast.len(), 3);
        let nfields = cast
            .clone()
            .execute::<StructArray>(&mut SESSION.create_execution_ctx())
            .unwrap()
            .struct_fields()
            .nfields();
        assert_eq!(nfields, 2);
        let expected = StructArray::new(
            FieldNames::from(["a", "a"]),
            vec![
                buffer![1i32, 2, 3].into_array(),
                buffer![10i64, 20, 30].into_array(),
            ],
            3,
            Validity::AllValid,
        );
        assert_arrays_eq!(cast, expected, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn cast_add_fields() {
        let names = FieldNames::from(["a", "b"]);
        let field1 = buffer![1i32, 2, 3].into_array();
        let field2 = buffer![10i64, 20, 30].into_array();
        let target_dtype = DType::struct_(
            [
                ("a", field1.dtype().clone()),
                ("b", field2.dtype().clone()),
                (
                    "c",
                    DType::Decimal(DecimalDType::new(38, 10), Nullability::Nullable),
                ),
            ],
            Nullability::NonNullable,
        );

        let struct_array =
            StructArray::try_new(names, vec![field1, field2], 3, Validity::NonNullable).unwrap();

        let result = struct_array
            .into_array()
            .cast(target_dtype.clone())
            .unwrap();
        assert_eq!(result.dtype(), &target_dtype);
        assert_eq!(result.len(), 3);
        let nfields = result
            .clone()
            .execute::<StructArray>(&mut SESSION.create_execution_ctx())
            .unwrap()
            .struct_fields()
            .nfields();
        assert_eq!(nfields, 3);
        let expected = StructArray::new(
            FieldNames::from(["a", "b", "c"]),
            vec![
                buffer![1i32, 2, 3].into_array(),
                buffer![10i64, 20, 30].into_array(),
                ConstantArray::new(
                    Scalar::null(DType::Decimal(
                        DecimalDType::new(38, 10),
                        Nullability::Nullable,
                    )),
                    3,
                )
                .into_array(),
            ],
            3,
            Validity::NonNullable,
        );
        assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    }
}
