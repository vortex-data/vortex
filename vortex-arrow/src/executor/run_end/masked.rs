// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export a masked constant to run-end form, with one run per run of its validity.

use arrow_array::Array as _;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::BooleanArray;
use arrow_array::make_array;
use arrow_array::new_null_array;
use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::masked::MaskedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::constant_to_run_end;
use super::finish_run_end;
use super::ree_data_type;
use super::ree_parts;
use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ExecuteArrowExt;
use crate::executor::execute_arrow_naive;

/// Export a [`Masked`] array over a [`Constant`] child to the run-end `data_type`, taking its runs
/// from the validity. Hands back any other array.
pub(super) fn export_masked(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let exported = match array.as_opt::<Masked>() {
        Some(masked) => masked_to_run_end(masked, data_type, options, ctx)?,
        None => None,
    };
    Ok(match exported {
        Some(arrow) => ArrowExport::Exported(arrow),
        None => ArrowExport::Unsupported(array),
    })
}

fn masked_to_run_end(
    masked: ArrayView<'_, Masked>,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    let (ends_type, values_field) = ree_parts(data_type)?;
    let len = masked.len();
    let validity = match masked.masked_validity() {
        Validity::AllInvalid => {
            return Ok(Some(new_null_array(
                &ree_data_type(ends_type, values_field),
                len,
            )));
        }
        Validity::AllValid | Validity::NonNullable => {
            let Some(constant) = masked.child().as_opt::<Constant>() else {
                return Ok(None);
            };
            let constant = ConstantArray::new(constant.scalar().clone().into_nullable(), len);
            let runs = constant_to_run_end(constant, ends_type, values_field, options, ctx)?;
            return finish_run_end(runs, ends_type, values_field).map(Some);
        }
        Validity::Array(validity) => validity,
    };
    let Some(constant) = masked.child().as_opt::<Constant>() else {
        return Ok(None);
    };
    if constant.scalar().is_null() {
        return Ok(Some(new_null_array(
            &ree_data_type(ends_type, values_field),
            len,
        )));
    }

    let bool_type = ree_data_type(ends_type, &Field::new("values", DataType::Boolean, false));
    let runs = execute_arrow_naive(validity, Some(&bool_type), options, ctx)?;
    let data = runs.to_data();
    let ends = data.child_data()[0].clone();
    let bools = BooleanArray::from(data.child_data()[1].clone());
    vortex_ensure!(
        bools.null_count() == 0,
        "Run-end validity of a masked array must not hold nulls"
    );
    let mask = BoolArray::new(
        BitBuffer::from(bools.values().clone()),
        Validity::NonNullable,
    );
    let values = ConstantArray::new(constant.scalar().clone(), bools.len())
        .into_array()
        .mask(mask.into_array())?;
    let arrow_values = values.execute_arrow_with_options(Some(values_field), options, ctx)?;
    let data = data
        .into_builder()
        .data_type(ree_data_type(ends_type, values_field))
        .child_data(vec![ends, arrow_values.to_data()])
        .build()?;
    Ok(Some(make_array(data)))
}
