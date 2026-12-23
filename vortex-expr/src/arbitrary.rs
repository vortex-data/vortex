// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::max;

use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;

use crate::ArrayExprExt;
use crate::Expression;
use crate::and_collect;
use crate::col;
use crate::compare_with_mode;
use crate::lit;
use crate::pack;

pub fn projection_expr(u: &mut Unstructured<'_>, dtype: &DType) -> AResult<Option<Expression>> {
    let Some(struct_dtype) = dtype.as_struct_fields_opt() else {
        return Ok(None);
    };

    let column_count = u.int_in_range::<usize>(0..=max(struct_dtype.nfields(), 10))?;

    let cols = (0..column_count)
        .map(|_| {
            let get_item = u.choose_iter(struct_dtype.names().iter())?;
            Ok((get_item.clone(), col(get_item.clone())))
        })
        .collect::<AResult<Vec<_>>>()?;

    Ok(Some(pack(cols, u.arbitrary()?)))
}

pub fn filter_expr(
    u: &mut Unstructured<'_>,
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> AResult<Option<Expression>> {
    let Some(struct_dtype) = array.dtype().as_struct_fields_opt() else {
        return Ok(None);
    };

    let filter_count = u.int_in_range::<usize>(0..=max(struct_dtype.nfields(), 10))?;

    let filters = (0..filter_count)
        .map(|_| {
            let (col, dtype) =
                u.choose_iter(struct_dtype.names().iter().zip(struct_dtype.fields()))?;
            random_comparison(u, col, &dtype, array, ctx)
        })
        .collect::<AResult<Vec<_>>>()?;

    Ok(and_collect(filters))
}

fn random_comparison(
    u: &mut Unstructured<'_>,
    name: &FieldName,
    dtype: &DType,
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> AResult<Expression> {
    let sampled = if !array.is_empty() && u.arbitrary()? {
        let row = u.choose_index(array.len())?;
        let values = array.clone().apply(&col(name.clone()));
        values
            .and_then(|values| values.execute_scalar(row, ctx))
            .ok()
    } else {
        None
    };
    let scalar = match sampled {
        Some(scalar) => scalar,
        None => random_scalar(u, dtype, &[])?,
    };
    Ok(compare_with_mode(
        arbitrary_comparison_operator(u)?,
        CompareMode::TOTAL_ORDER,
        col(name.clone()),
        lit(scalar),
    ))
}

fn arbitrary_comparison_operator(u: &mut Unstructured<'_>) -> AResult<CompareOperator> {
    Ok(match u.int_in_range(0..=5)? {
        0 => CompareOperator::Eq,
        1 => CompareOperator::NotEq,
        2 => CompareOperator::Gt,
        3 => CompareOperator::Gte,
        4 => CompareOperator::Lt,
        5 => CompareOperator::Lte,
        _ => unreachable!("range 0..=5"),
    })
}
