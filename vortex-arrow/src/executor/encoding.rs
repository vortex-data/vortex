// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export through the encoding exporters of an [`ArrowSession`](crate::ArrowSession).

use arrow_array::Array as _;
use arrow_schema::DataType;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::ExecutionConfig;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::SessionExt;

use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowSession;
use crate::ArrowTypeKind;
use crate::session::ArrowSessionExt;

/// Export `array` through the session's encoding exporters for the kind of `data_type`,
/// stepping execution until one accepts or the array is canonical.
pub(super) fn export_by_encoding(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    export_registered(array, data_type, options, ctx, false)
}

pub(super) fn export_custom(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    export_registered(array, data_type, options, ctx, true)
}

fn export_registered(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
    custom_only: bool,
) -> VortexResult<ArrowExport> {
    if array.is_empty() {
        return Ok(ArrowExport::Unsupported(array));
    }
    let kind = ArrowTypeKind::of(data_type);
    let Some(exporters) = ctx
        .read_session_var::<ArrowSession, _>(|arrow| arrow.encoding_exporters(kind))
        .unwrap_or_else(|| ctx.session().arrow().encoding_exporters(kind))
    else {
        return Ok(ArrowExport::Unsupported(array));
    };

    let len = array.len();
    let max_iterations = ctx.session().get::<ExecutionConfig>().max_iterations;
    let mut current = array;
    for iteration in 0..=max_iterations {
        for exporter in exporters.iter().filter(|exporter| !exporter.builtin).chain(
            exporters
                .iter()
                .filter(|exporter| exporter.builtin && !custom_only),
        ) {
            if exporter.encoding != current.encoding_id() {
                continue;
            }
            match (exporter.export)(current, data_type, options, ctx)? {
                ArrowExport::Exported(arrow) => {
                    vortex_ensure_eq!(
                        arrow.len(),
                        len,
                        "Arrow array length does not match Vortex array length after conversion to {:?}",
                        arrow
                    );
                    vortex_ensure!(
                        arrow.data_type().equals_datatype(data_type),
                        "Arrow exporter returned {} instead of {data_type}",
                        arrow.data_type()
                    );
                    return Ok(ArrowExport::Exported(arrow));
                }
                ArrowExport::Unsupported(array) => current = array,
            }
        }
        if custom_only || current.is::<AnyCanonical>() {
            return Ok(ArrowExport::Unsupported(current));
        }
        if iteration == max_iterations {
            break;
        }
        current = current.execute::<ArrayRef>(ctx)?;
    }
    vortex_bail!(
        "Exceeded maximum iterations ({max_iterations}) while exporting {} to {data_type}",
        current.encoding_id()
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::BooleanArray;
    use arrow_array::DictionaryArray;
    use arrow_array::Int32Array;
    use arrow_array::RunArray;
    use arrow_array::StringArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::ArrayVTable;
    use vortex_array::ExecutionConfig;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::SliceArray;
    use vortex_array::scalar::Scalar;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrowEncodingExportFn;
    use crate::ArrowExport;
    use crate::ArrowExportOptions;
    use crate::ArrowSessionExt;
    use crate::ArrowTypeKind;
    use crate::ExecuteArrowExt;

    /// Exports a constant of length 3 as all false, the marker these tests look for.
    fn false_if_len_3(
        array: ArrayRef,
        _: &DataType,
        _: &ArrowExportOptions,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        if array.len() != 3 {
            return Ok(ArrowExport::Unsupported(array));
        }
        Ok(ArrowExport::Exported(Arc::new(BooleanArray::from(vec![
            false;
            3
        ]))))
    }

    fn pass(
        array: ArrayRef,
        _: &DataType,
        _: &ArrowExportOptions,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        Ok(ArrowExport::Unsupported(array))
    }

    fn wrong_len(
        _: ArrayRef,
        _: &DataType,
        _: &ArrowExportOptions,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        Ok(ArrowExport::Exported(Arc::new(BooleanArray::from(vec![
            false,
        ]))))
    }

    fn session_with(exporters: &[ArrowEncodingExportFn]) -> VortexSession {
        let session = VortexSession::empty();
        for export in exporters {
            session.arrow().register_encoding_exporter(
                ArrowTypeKind::of(&DataType::Boolean),
                Constant.id(),
                *export,
            );
        }
        session
    }

    fn export(array: ArrayRef, session: &VortexSession) -> VortexResult<ArrowArrayRef> {
        let field = Field::new("b", DataType::Boolean, false);
        array.execute_arrow(Some(&field), &mut session.create_execution_ctx())
    }

    fn true_count(arrow: &ArrowArrayRef) -> usize {
        arrow.as_boolean().true_count()
    }

    #[test]
    fn exporter_sees_matching_encoding() -> VortexResult<()> {
        let session = session_with(&[false_if_len_3]);

        let marked = export(
            ConstantArray::new(Scalar::from(true), 3).into_array(),
            &session,
        )?;
        assert_eq!(true_count(&marked), 0);

        let constant = export(
            ConstantArray::new(Scalar::from(true), 4).into_array(),
            &session,
        )?;
        assert_eq!(true_count(&constant), 4);

        let canonical = export(
            BoolArray::from_iter([true, true, true]).into_array(),
            &session,
        )?;
        assert_eq!(true_count(&canonical), 3);
        Ok(())
    }

    #[test]
    fn exporter_sees_stepped_array() -> VortexResult<()> {
        let session = session_with(&[false_if_len_3]);
        let constant = ConstantArray::new(Scalar::from(true), 5).into_array();
        let sliced = SliceArray::new(constant, 1..4).into_array();

        session.register(ExecutionConfig { max_iterations: 0 });
        let error = export(sliced.clone(), &session).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Exceeded maximum iterations (0)")
        );

        session.register(ExecutionConfig { max_iterations: 1 });
        assert_eq!(true_count(&export(sliced, &session)?), 0);
        Ok(())
    }

    #[test]
    fn canonical_result_at_iteration_limit() -> VortexResult<()> {
        let session = session_with(&[pass]);
        session.register(ExecutionConfig { max_iterations: 1 });
        let array = BoolArray::from_iter([false, true, false, true, true]).into_array();
        let sliced = SliceArray::new(array, 1..4).into_array();
        assert_eq!(
            export(sliced, &session)?.as_boolean(),
            &BooleanArray::from(vec![true, false, true])
        );
        Ok(())
    }

    #[test]
    fn exporters_run_in_registration_order() -> VortexResult<()> {
        let constant = ConstantArray::new(Scalar::from(true), 3).into_array();

        let session = session_with(&[pass, false_if_len_3]);
        assert_eq!(true_count(&export(constant.clone(), &session)?), 0);

        let session = session_with(&[false_if_len_3, wrong_len]);
        assert_eq!(true_count(&export(constant, &session)?), 0);
        Ok(())
    }

    #[test]
    fn reused_context_observes_exporter_and_session_registration() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let constant = ConstantArray::new(Scalar::from(true), 3).into_array();
        let field = Field::new("b", DataType::Boolean, false);
        assert_eq!(
            true_count(&constant.clone().execute_arrow(Some(&field), &mut ctx)?),
            3
        );

        session.arrow().register_encoding_exporter(
            ArrowTypeKind::of(&DataType::Boolean),
            Constant.id(),
            false_if_len_3,
        );
        assert_eq!(
            true_count(&constant.clone().execute_arrow(Some(&field), &mut ctx)?),
            0
        );
        let mut clone = ctx.clone();
        session.register(VortexSession::empty().arrow().clone());
        for ctx in [&mut ctx, &mut clone] {
            assert_eq!(
                true_count(&constant.clone().execute_arrow(Some(&field), ctx)?),
                3
            );
        }
        Ok(())
    }

    #[test]
    fn wrong_length_errors() {
        let session = session_with(&[wrong_len]);
        let constant = ConstantArray::new(Scalar::from(true), 3).into_array();
        assert!(export(constant, &session).is_err());
    }

    #[test]
    fn custom_exporters_precede_builtins() -> VortexResult<()> {
        let constant = ConstantArray::new(true, 3).into_array();
        let arrays = [
            constant.clone(),
            RunEnd::try_new(
                PrimitiveArray::from_iter([3u32]).into_array(),
                BoolArray::from_iter([true]).into_array(),
                &mut VortexSession::empty().create_execution_ctx(),
            )?
            .into_array(),
            DictArray::try_new(
                PrimitiveArray::from_iter([0u8, 0, 0]).into_array(),
                BoolArray::from_iter([true]).into_array(),
            )?
            .into_array(),
            ChunkedArray::try_new(
                [
                    ConstantArray::new(true, 1).into_array(),
                    ConstantArray::new(true, 2).into_array(),
                ],
                constant.dtype().clone(),
            )?
            .into_array(),
        ];
        for target in [
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Boolean)),
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Boolean, true)),
            ),
        ] {
            let session = VortexSession::empty();
            for array in &arrays {
                session.arrow().register_encoding_exporter(
                    ArrowTypeKind::of(&target),
                    array.encoding_id(),
                    |array, target, _, _| {
                        if matches!(target, DataType::Dictionary(..)) {
                            return Ok(ArrowExport::Exported(Arc::new(DictionaryArray::<
                                Int32Type,
                            >::try_new(
                                Int32Array::from(vec![0; array.len()]),
                                Arc::new(BooleanArray::from(vec![false])),
                            )?)));
                        }
                        Ok(ArrowExport::Exported(arrow_cast::cast(
                            &BooleanArray::from(vec![false; array.len()]),
                            target,
                        )?))
                    },
                );
                let exported = array.clone().execute_arrow(
                    Some(&Field::new("", target.clone(), false)),
                    &mut session.create_execution_ctx(),
                )?;
                assert_eq!(
                    true_count(&arrow_cast::cast(&exported, &DataType::Boolean)?),
                    0
                );
            }
        }
        Ok(())
    }

    #[test]
    fn exporter_checks_nested_types_but_allows_field_names() -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrow().register_encoding_exporter(
            ArrowTypeKind::run_end_encoded(),
            Constant.id(),
            |_, _, _, _| {
                let values = DictionaryArray::<Int32Type>::try_new(
                    Int32Array::from(vec![0]),
                    Arc::new(StringArray::from(vec!["a"])),
                )?;
                Ok(ArrowExport::Exported(Arc::new(
                    RunArray::<Int32Type>::try_new(&Int32Array::from(vec![3]), &values)?,
                )))
            },
        );
        for keys in [DataType::Int32, DataType::Int64] {
            let target = DataType::RunEndEncoded(
                Arc::new(Field::new("ends", DataType::Int32, false)),
                Arc::new(Field::new(
                    "dictionary",
                    DataType::Dictionary(Box::new(keys.clone()), Box::new(DataType::Utf8)),
                    true,
                )),
            );
            let result = ConstantArray::new("a", 3).execute_arrow(
                Some(&Field::new("", target, false)),
                &mut session.create_execution_ctx(),
            );
            if keys == DataType::Int32 {
                assert_eq!(result?.len(), 3);
            } else {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("Arrow exporter returned")
                );
            }
        }
        Ok(())
    }
}
