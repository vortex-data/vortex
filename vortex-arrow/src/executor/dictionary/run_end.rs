// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export run-end arrays to Arrow dictionaries by viewing the runs as dictionary codes.

use arrow_schema::DataType;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::RunEnd;
use vortex_error::VortexResult;

use crate::ArrowExport;
use crate::ArrowExportOptions;

/// Export a run-end array to a dictionary target whose values are the run values, so that no
/// values are hashed.
pub(super) fn export_run_end(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let run_end = match array.try_downcast::<RunEnd>() {
        Ok(run_end) => run_end,
        Err(array) => return Ok(ArrowExport::Unsupported(array)),
    };
    let dict = run_end.to_dict(ctx)?.into_array();
    super::export_dictionary(dict, data_type, options, ctx)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use arrow_array::Array as _;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::types::UInt8Type;
    use arrow_cast::cast;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn dict_utf8(key: DataType) -> DataType {
        DataType::Dictionary(Box::new(key), Box::new(DataType::Utf8))
    }

    /// Exports `array` to `target` and checks it against the flat Utf8 export.
    fn export_checked(array: &ArrayRef, target: &DataType) -> VortexResult<arrow_array::ArrayRef> {
        let nullable = array.dtype().is_nullable();
        let mut ctx = SESSION.create_execution_ctx();
        let exported = array
            .clone()
            .execute_arrow(Some(&Field::new("", target.clone(), nullable)), &mut ctx)?;
        assert_eq!(exported.data_type(), target);
        let expected = array
            .clone()
            .execute_arrow(Some(&Field::new("", DataType::Utf8, nullable)), &mut ctx)?;
        assert_eq!(&cast(exported.as_ref(), &DataType::Utf8)?, &expected);
        Ok(exported)
    }

    fn runs(ends: Vec<u32>, values: ArrayRef) -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        Ok(RunEnd::try_new(
            PrimitiveArray::from_iter(ends).into_array(),
            values,
            &mut ctx,
        )?
        .into_array())
    }

    fn aba() -> VortexResult<ArrayRef> {
        runs(
            vec![3, 5, 9],
            VarBinViewArray::from_iter_str(["a", "b", "a"]).into_array(),
        )
    }

    #[test]
    fn runs_become_keys_without_hashing() -> VortexResult<()> {
        let exported = export_checked(&aba()?, &dict_utf8(DataType::Int32))?;
        let dict = exported.as_dictionary::<Int32Type>();
        assert_eq!(dict.values().len(), 3);
        assert_eq!(dict.keys().values(), &[0, 0, 0, 1, 1, 2, 2, 2, 2]);
        Ok(())
    }

    #[test]
    fn nullable_run_values() -> VortexResult<()> {
        let values =
            VarBinViewArray::from_iter_nullable_str([Some("a"), None, Some("b")]).into_array();
        let exported = export_checked(&runs(vec![2, 4, 5], values)?, &dict_utf8(DataType::Int32))?;
        assert_eq!(exported.as_dictionary::<Int32Type>().values().len(), 3);
        Ok(())
    }

    #[test]
    fn every_slice_matches_flat_export() -> VortexResult<()> {
        let array = aba()?;
        for start in 0..9 {
            for end in start + 1..=9 {
                export_checked(&array.slice(start..end)?, &dict_utf8(DataType::Int32))?;
            }
        }
        Ok(())
    }

    #[test]
    fn too_many_runs_for_keys_fall_back_to_hashing() -> VortexResult<()> {
        let ends = (1..=300u32).collect();
        let values =
            VarBinViewArray::from_iter_str((0..300).map(|i| if i % 2 == 0 { "a" } else { "b" }))
                .into_array();
        let exported = export_checked(&runs(ends, values)?, &dict_utf8(DataType::UInt8))?;
        assert_eq!(exported.as_dictionary::<UInt8Type>().values().len(), 2);
        Ok(())
    }
}
