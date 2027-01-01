// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Filter;
use crate::arrays::RunEnd;
use crate::arrays::Slice;
use crate::arrays::Widen;
use crate::arrays::WidenArray;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::filter::FilterReduceAdaptor;
use crate::arrays::runend::RunEndArrayExt;
use crate::arrays::runend::RunEndArraySlotsExt;
use crate::arrays::slice::SliceReduceAdaptor;
use crate::arrays::widen::WidenSlots;
use crate::dtype::DType;
use crate::optimizer::kernels::ArrayKernels;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNullReduce;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::fill_null::FillNullReduceAdaptor;
use crate::scalar_fn::builtin::mask::Mask as MaskFn;
use crate::scalar_fn::builtin::mask::MaskReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, Widen, const { &CastReduceAdaptor(Widen) });
    kernels.register_reduce_parent_rule(
        AssertNotNull,
        Widen,
        const { &AssertNotNullReduce(Widen) },
    );
    kernels.register_reduce_parent_rule(FillNull, Widen, const { &FillNullReduceAdaptor(Widen) });
    kernels.register_reduce_parent_rule(Filter, Widen, const { &FilterReduceAdaptor(Widen) });
    kernels.register_reduce_parent_rule(MaskFn, Widen, const { &MaskReduceAdaptor(Widen) });
    kernels.register_reduce_parent_rule(Slice, Widen, const { &SliceReduceAdaptor(Widen) });
}

pub(crate) fn register_write_parent_rules(kernels: &ArrayKernels) {
    kernels.register_reduce_parent_rule(Widen, Dict, const { &WidenDictionaryValues });
    kernels.register_reduce_parent_rule(Widen, RunEnd, const { &WidenRunEndValues });
}

/// Pushes a decimal [`Widen`] into `Dict.values` during restricted-edition writes.
///
/// Executing a decimal [`Widen`] expands its child, which would lose dictionary codes even when
/// `vortex.dict` and legacy `vortex.decimal` are permitted.
#[derive(Debug)]
struct WidenDictionaryValues;

impl ArrayParentReduceRule<Dict> for WidenDictionaryValues {
    type Parent = Widen;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, Dict>,
        parent: ArrayView<'_, Widen>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != WidenSlots::VALUES {
            return Ok(None);
        }

        let DType::Decimal(decimal_dtype, _) = parent.dtype() else {
            return Ok(None);
        };

        let values = child.values();
        let widened_values = WidenArray::try_new(
            values.clone(),
            DType::Decimal(*decimal_dtype, values.dtype().nullability()),
        )?
        .into_array();

        let dict = DictArray::try_new(child.codes().clone(), widened_values)?;

        // SAFETY: `widened_values` has the same length as `child.values()` and `child.codes()` is
        // unchanged, so the set of referenced dictionary indices is preserved.
        let dict = unsafe { dict.set_all_values_referenced(child.has_all_values_referenced()) };

        Ok(Some(dict.into_array()))
    }
}

/// Pushes a decimal [`Widen`] into `RunEnd.values` during restricted-edition writes.
///
/// Executing a decimal [`Widen`] expands its child, which would lose run ends even when
/// `vortex.runend` and legacy `vortex.decimal` are permitted.
#[derive(Debug)]
struct WidenRunEndValues;

impl ArrayParentReduceRule<RunEnd> for WidenRunEndValues {
    type Parent = Widen;

    fn reduce_parent(
        &self,
        child: ArrayView<'_, RunEnd>,
        parent: ArrayView<'_, Widen>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != WidenSlots::VALUES {
            return Ok(None);
        }

        if !matches!(parent.dtype(), DType::Decimal(..)) {
            return Ok(None);
        }

        let widened_values =
            WidenArray::try_new(child.values().clone(), parent.dtype().clone())?.into_array();

        // SAFETY: `child` is a valid `RunEndArray`, `widened_values` has the same length and
        // nullability as `child.values()`, and `ends`, `offset`, and `len` are unchanged.
        let runend = unsafe {
            RunEnd::new_unchecked(
                child.ends().clone(),
                widened_values,
                child.offset(),
                child.len(),
            )
        };

        Ok(Some(runend.into_array()))
    }
}
