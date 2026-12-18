// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export a dictionary to run-end form, with one run per run of its codes.

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::make_array;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_select::take::take;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_error::VortexResult;

use super::ree_data_type;
use super::ree_parts;
use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowSessionExt;
use crate::ExecuteArrowExt;
use crate::dtype::to_data_type_naive;
use crate::executor::execute_arrow_naive;

/// Export a [`Dict`] array to the run-end `data_type` by exporting its codes as runs and taking
/// the values of each run. Hands back any other array.
///
/// Runs come from code boundaries, so two adjacent runs can hold equal values when two codes map
/// to equal values. Arrow allows this.
pub(super) fn export_dict(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let exported = match array.as_opt::<Dict>() {
        Some(dict) => dict_to_run_end(dict, data_type, options, ctx)?,
        None => None,
    };
    Ok(match exported {
        Some(arrow) => ArrowExport::Exported(arrow),
        None => ArrowExport::Unsupported(array),
    })
}

fn dict_to_run_end(
    dict: ArrayView<'_, Dict>,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    let codes = dict.codes();
    let values = dict.values();
    let (ends_type, values_field) = ree_parts(data_type)?;

    let codes_field = Field::new(
        "values",
        to_data_type_naive(codes.dtype())?,
        codes.dtype().is_nullable(),
    );
    let runs = execute_arrow_naive(
        codes.clone(),
        Some(&ree_data_type(ends_type, &codes_field)),
        options,
        ctx,
    )?;
    let data = runs.to_data();
    let ends = data.child_data()[0].clone();
    let run_codes = make_array(data.child_data()[1].clone());
    let dictionary_target = matches!(values_field.data_type(), DataType::Dictionary(..));
    let taken = if dictionary_target || values.len() > run_codes.len() {
        let codes = ctx
            .session()
            .arrow()
            .from_arrow_array(run_codes, &codes_field)?;
        let values = if dictionary_target {
            DictArray::try_new(codes, values.clone())?.into_array()
        } else {
            values.take(codes)?
        };
        values.execute_arrow_with_options(Some(values_field), options, ctx)?
    } else {
        let arrow_values =
            values
                .clone()
                .execute_arrow_with_options(Some(values_field), options, ctx)?;
        take(arrow_values.as_ref(), run_codes.as_ref(), None)?
    };
    let data = data
        .into_builder()
        .data_type(ree_data_type(ends_type, values_field))
        .child_data(vec![ends, taken.to_data()])
        .build()?;
    Ok(Some(make_array(data)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array as _;
    use arrow_array::Int64Array;
    use arrow_array::RunArray;
    use arrow_array::StringArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_cast::cast;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::ArrayVTable;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinView;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::ArrowExport;
    use crate::ArrowSessionExt;
    use crate::ArrowTypeKind;
    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn ree_utf8() -> DataType {
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Utf8, true)),
        )
    }

    fn export(array: ArrayRef) -> VortexResult<arrow_array::ArrayRef> {
        let field = Field::new("", ree_utf8(), array.dtype().is_nullable());
        array.execute_arrow(Some(&field), &mut SESSION.create_execution_ctx())
    }

    fn flat(arrow: &arrow_array::ArrayRef) -> VortexResult<StringArray> {
        Ok(cast(arrow.as_ref(), &DataType::Utf8)?
            .as_string::<i32>()
            .clone())
    }

    fn values() -> ArrayRef {
        VarBinViewArray::from_iter_str(["a", "b", "a"]).into_array()
    }

    #[test]
    fn referenced_dict_exports_code_runs() -> VortexResult<()> {
        let codes = PrimitiveArray::from_iter([2u8, 2, 0, 0, 1, 1]).into_array();
        let dict = unsafe { DictArray::try_new(codes, values())?.set_all_values_referenced(true) };
        let exported = export(dict.into_array())?;
        let runs = exported
            .as_any()
            .downcast_ref::<RunArray<Int32Type>>()
            .ok_or_else(|| vortex_err!("expected a RunArray"))?;
        assert_eq!(runs.run_ends().values(), &[2, 4, 6]);
        assert_eq!(
            flat(&exported)?,
            StringArray::from(vec!["a", "a", "a", "a", "b", "b"])
        );
        Ok(())
    }

    #[test]
    fn null_codes_export_null_runs() -> VortexResult<()> {
        let codes = PrimitiveArray::from_option_iter([
            Some(2u8),
            Some(2),
            Some(3),
            Some(0),
            Some(1),
            None,
            None,
            Some(0),
        ])
        .into_array();
        let values =
            VarBinViewArray::from_iter_nullable_str([Some("a"), None, Some("b"), Some("a")]);
        let dict = DictArray::try_new(codes, values.into_array())?.into_array();
        for values_type in [
            DataType::Utf8,
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            DataType::Dictionary(Box::new(DataType::UInt64), Box::new(DataType::Utf8)),
        ] {
            let target = DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", values_type, true)),
            );
            let exported = dict.clone().execute_arrow(
                Some(&Field::new("", target.clone(), true)),
                &mut SESSION.create_execution_ctx(),
            )?;
            assert_eq!(exported.data_type(), &target);
            assert_eq!(
                flat(&exported)?,
                StringArray::from(vec![
                    Some("b"),
                    Some("b"),
                    Some("a"),
                    Some("a"),
                    None,
                    None,
                    None,
                    Some("a"),
                ])
            );
            let runs = exported
                .as_any()
                .downcast_ref::<RunArray<Int32Type>>()
                .ok_or_else(|| vortex_err!("expected a RunArray"))?;
            assert_eq!(runs.run_ends().values(), &[2, 3, 4, 5, 7, 8]);
            if let DataType::Dictionary(..) = runs.values().data_type() {
                let dictionary = runs.values().as_any_dictionary();
                assert_eq!(
                    dictionary.values().as_string::<i32>(),
                    &StringArray::from(vec![Some("a"), None, Some("b"), Some("a")])
                );
                assert_eq!(
                    cast(dictionary.keys(), &DataType::Int64)?.as_ref(),
                    &Int64Array::from(vec![Some(2), Some(3), Some(0), Some(1), None, Some(0)])
                        as &dyn arrow_array::Array
                );
            }
        }
        Ok(())
    }

    #[test]
    fn sliced_dict_exports_slice_values() -> VortexResult<()> {
        let codes = PrimitiveArray::from_iter([0u8, 0, 1, 1, 1, 2, 2, 0]).into_array();
        let dict = DictArray::try_new(codes, values())?.into_array();
        let expected = ["a", "a", "b", "b", "b", "a", "a", "a"];
        for range in [0..8, 1..7, 2..5, 3..4] {
            let exported = export(dict.slice(range.clone())?)?;
            assert_eq!(
                flat(&exported)?,
                StringArray::from(expected[range].to_vec())
            );
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::one_row_runs(1)]
    #[case::repeated_codes(3)]
    fn values_longer_than_runs_preserve_code_runs(#[case] run_len: usize) -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrow().register_encoding_exporter(
            ArrowTypeKind::of(&DataType::Utf8),
            VarBinView.id(),
            |array, _, _, _| {
                assert_eq!(array.len(), 2, "export only the selected run values");
                Ok(ArrowExport::Unsupported(array))
            },
        );
        let codes = PrimitiveArray::from_option_iter(
            [Some(1u8), Some(2), Some(0), None]
                .into_iter()
                .flat_map(|code| std::iter::repeat_n(code, run_len)),
        )
        .into_array();
        let dict = DictArray::try_new(codes, values())?.into_array();
        for (range, expected) in [
            (1..3, vec![Some("a"), Some("a")]),
            (2..4, vec![Some("a"), None]),
        ] {
            let exported = dict
                .slice(range.start * run_len..range.end * run_len)?
                .execute_arrow(
                    Some(&Field::new("", ree_utf8(), true)),
                    &mut session.create_execution_ctx(),
                )?;
            assert_eq!(exported.data_type(), &ree_utf8());
            assert_eq!(
                exported.as_run::<Int32Type>().run_ends().values(),
                &[i32::try_from(run_len)?, i32::try_from(2 * run_len)?]
            );
            assert_eq!(
                flat(&exported)?,
                StringArray::from_iter(
                    expected
                        .into_iter()
                        .flat_map(|value| std::iter::repeat_n(value, run_len))
                )
            );
        }
        Ok(())
    }
}
