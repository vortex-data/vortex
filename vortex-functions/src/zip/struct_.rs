// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::BitOr;
use std::ops::Not;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::builtins::ArrayFunctions;
use crate::zip::ZipKernel;

impl ZipKernel for Struct {
    fn zip(
        if_true: ArrayView<'_, Struct>,
        if_false: &ArrayRef,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(if_false) = if_false.as_opt::<Struct>() else {
            return Ok(None);
        };
        assert_eq!(
            if_true.names(),
            if_false.names(),
            "input arrays to zip must have the same field names",
        );

        // Evaluate the mask once, like `Zip` itself, rather than once per field. Fields that
        // ignore the mask would otherwise never surface its errors.
        // Null mask entries select `if_false`, matching `Zip`'s SQL ELSE semantics.
        let mask = mask.clone().fill_null(false)?.execute::<Mask>(ctx)?;
        let mask_array = mask.clone().into_array();

        let fields = if_true
            .iter_unmasked_fields()
            .zip(if_false.iter_unmasked_fields())
            .map(|(t, f)| mask_array.zip(t.clone(), f.clone()))
            .collect::<VortexResult<Vec<_>>>()?;

        let v1 = if_true.validity()?;
        let v2 = if_false.validity()?;
        let validity = match (&v1, &v2) {
            (Validity::NonNullable, Validity::NonNullable) => Validity::NonNullable,
            (Validity::AllValid, Validity::AllValid) => Validity::AllValid,
            (Validity::AllInvalid, Validity::AllInvalid) => Validity::AllInvalid,

            (v1, v2) => {
                let v1m = v1.execute_mask(if_true.len(), ctx)?;
                let v2m = v2.execute_mask(if_false.len(), ctx)?;

                let combined = v1m.bitand(&mask).bitor(&v2m.bitand(&mask.not()));
                Validity::from_mask(
                    combined,
                    if_true.dtype().nullability() | if_false.dtype().nullability(),
                )
            }
        };

        Ok(Some(
            StructArray::try_new(if_true.names().clone(), fields, if_true.len(), validity)?
                .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::RecursiveCanonical;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::builtins::ArrayFunctions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();

        vortex_array::initialize(&session);

        crate::initialize(&session);

        session
    });

    #[test]
    fn test_validity_zip_both_validity_array() {
        let ctx = SESSION.create_execution_ctx();
        // Both structs have Validity::Array
        let if_true = StructArray::new(
            FieldNames::from_iter(["field"]),
            vec![PrimitiveArray::from_iter([1, 2, 3, 4]).into_array()],
            4,
            Validity::from_iter([true, false, true, false]),
        )
        .into_array();

        let if_false = StructArray::new(
            FieldNames::from_iter(["field"]),
            vec![PrimitiveArray::from_iter([10, 20, 30, 40]).into_array()],
            4,
            Validity::from_iter([false, true, false, true]),
        )
        .into_array();

        let mask = Mask::from_iter([false, false, true, false]);

        let result = mask.into_array().zip(if_true, if_false).unwrap();

        insta::assert_snapshot!(result.display_table(&ctx), @r"
        ┌───────┐
        │ field │
        ├───────┤
        │ null  │
        ├───────┤
        │ 20i32 │
        ├───────┤
        │ 3i32  │
        ├───────┤
        │ 40i32 │
        └───────┘
        ");
    }

    #[test]
    fn test_validity_zip_allvalid_and_array() {
        let ctx = SESSION.create_execution_ctx();
        let if_true = StructArray::new(
            FieldNames::from_iter(["a"]),
            vec![PrimitiveArray::from_iter([1, 2, 3, 4]).into_array()],
            4,
            Validity::AllValid,
        )
        .into_array();

        let if_false = StructArray::new(
            FieldNames::from_iter(["a"]),
            vec![PrimitiveArray::from_iter([10, 20, 30, 40]).into_array()],
            4,
            Validity::from_iter([false, false, true, true]),
        )
        .into_array();

        let mask = Mask::from_iter([true, false, false, false]);

        let result = mask.into_array().zip(if_true, if_false).unwrap();

        insta::assert_snapshot!(result.display_table(&ctx), @r"
        ┌───────┐
        │   a   │
        ├───────┤
        │ 1i32  │
        ├───────┤
        │ null  │
        ├───────┤
        │ 30i32 │
        ├───────┤
        │ 40i32 │
        └───────┘
        ");
    }

    /// A struct whose fields ignore the mask still evaluates it once, so batch execution reports
    /// a failing mask like a row read does.
    #[test]
    fn zip_evaluates_mask_for_mask_independent_fields() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let branch = || -> ArrayRef {
            StructArray::new(
                FieldNames::from_iter(["a"]),
                vec![NullArray::new(1).into_array()],
                1,
                Validity::AllValid,
            )
            .into_array()
        };
        // Casting i64::MAX to i32 fails, so the mask cannot be evaluated.
        let mask = PrimitiveArray::from_iter([i64::MAX])
            .into_array()
            .cast(DType::Primitive(PType::I32, Nullability::NonNullable))?
            .compare(
                ConstantArray::new(0i32, 1).into_array(),
                CompareOperator::Gt,
                CompareMode::TOTAL_ORDER,
            )?;
        let zipped = mask.zip(branch(), branch())?;

        assert!(zipped.execute_scalar(0, &mut ctx).is_err());
        assert!(zipped.execute::<RecursiveCanonical>(&mut ctx).is_err());
        Ok(())
    }

    /// A struct without fields has no field zip to execute the mask, but the mask still
    /// executes, as it does for a zip of any other encoding, so an error in it is not hidden.
    #[test]
    fn test_zip_no_fields_executes_mask() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // The validity is an array, so the cast fails when it executes, not when it is optimized.
        let validity = Validity::Array(BoolArray::from_iter([false]).into_array());
        let failing_mask = BoolArray::new(BitBuffer::from_iter([true]), validity)
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;
        let no_fields =
            || StructArray::new(FieldNames::default(), vec![], 1, Validity::NonNullable);

        let result = failing_mask
            .zip(no_fields().into_array(), no_fields().into_array())?
            .execute::<ArrayRef>(&mut ctx);

        assert!(result.is_err(), "expected the failing mask to fail the zip");
        Ok(())
    }
}
