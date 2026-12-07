// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared validity masking and `Masked` parent pushdown for fixed-width canonical arrays.

use vortex_error::VortexResult;

use super::FixedWidthArray;
use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Masked;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::mask::MaskReduce;
use crate::validity::Validity;

impl<V: FixedWidthArray> MaskReduce for V {
    const VALIDITY_IS_METADATA_ONLY: bool = true;

    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let validity = array.validity()?.and(Validity::Array(mask.clone()))?;
        let masked = V::with_buffer_handle(
            array.dtype(),
            V::buffer_handle(array),
            array.len(),
            validity,
        )?;

        Ok(Some(masked.into_array()))
    }
}

/// Rule to push down validity masking from a [`Masked`] parent into a fixed-width child.
///
/// The parent's validity is merged with the child's validity, removing the `Masked` wrapper.
#[derive(Default, Debug)]
pub(crate) struct FixedWidthMaskedValidityRule;

impl<V: FixedWidthArray> ArrayParentReduceRule<V> for FixedWidthMaskedValidityRule {
    type Parent = Masked;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ArrayView<'_, Masked>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // TODO(joe): make this lazy
        let validity = array.validity()?.and(parent.validity()?)?;
        let masked = V::with_buffer_handle(
            array.dtype(),
            V::buffer_handle(array),
            array.len(),
            validity,
        )?;

        Ok(Some(masked.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::DecimalArray;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::arrays::PrimitiveArray;
    use crate::compute::conformance::mask::test_mask_conformance;
    use crate::dtype::DecimalDType;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::primitive(
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), Some(4), None]).into_array()
    )]
    #[case::decimal(
        DecimalArray::from_iter([10i32, 20, 30, 40, 50], DecimalDType::new(5, 1)).into_array()
    )]
    #[case::fixed_size_binary(
        FixedSizeBinaryArray::from_option_iter(
            [Some(b"aa"), None, Some(b"cc"), Some(b"dd"), None],
            2,
        )
        .into_array()
    )]
    fn test_mask_fixed_width_conformance(#[case] array: ArrayRef) {
        test_mask_conformance(&array, &mut SESSION.create_execution_ctx());
    }
}
