// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::filter::FilterReduce;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::BitSplit;
use crate::BitSplitArrayExt;

impl FilterReduce for BitSplit {
    fn filter(array: ArrayView<'_, Self>, mask: &Mask) -> VortexResult<Option<ArrayRef>> {
        array
            .map_parts(|part| part.filter(mask.clone()))
            .map(|filtered| Some(filtered.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::compute::conformance::filter::test_filter_conformance;
    use vortex_session::VortexSession;

    use crate::BitSplit;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_filter_bit_split_conformance() {
        let mut ctx = SESSION.create_execution_ctx();
        let floats = PrimitiveArray::from_iter([1.5f32, -0.0, 42.25, f32::INFINITY, -3.5]);
        let array = BitSplit::split_float_exponent(&floats, &mut ctx).unwrap();
        test_filter_conformance(&array.into_array(), &mut ctx);

        let nullable =
            PrimitiveArray::from_option_iter([Some(10u32), None, Some(300_000), Some(42), None]);
        let array = BitSplit::split(&nullable, 3, [8, 8, 16], &mut ctx).unwrap();
        test_filter_conformance(&array.into_array(), &mut ctx);
    }
}
