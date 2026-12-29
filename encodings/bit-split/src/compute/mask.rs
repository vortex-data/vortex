// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskExpr;
use vortex_array::scalar_fn::builtin::mask::MaskReduce;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;

impl MaskReduce for BitSplit {
    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        // Validity lives solely in slot 0; remaining parts hold undefined bits in null slots.
        let masked_first =
            MaskExpr::try_new(array.first_part().clone(), mask.clone())?.into_array();
        array
            .with_first_part(masked_first)
            .map(|a| Some(a.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::compute::conformance::mask::test_mask_conformance;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BitSplit;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_mask_bit_split_conformance() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_iter([1.5f64, -2.0, 0.0, 99.5, -1e-10]);
        let encoded = BitSplit::split_float_exponent(&input, &mut ctx)?;
        test_mask_conformance(&encoded.into_array(), &mut ctx);
        Ok(())
    }
}
