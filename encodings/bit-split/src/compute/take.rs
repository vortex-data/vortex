// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::dict::TakeReduce;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArrayExt;

impl TakeReduce for BitSplit {
    fn take(array: ArrayView<'_, Self>, indices: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        // Taking with nullable indices would make every remaining part nullable, violating the
        // invariant that validity belongs to slot 0 alone. Fall back to the canonical path.
        if indices.dtype().is_nullable() {
            return Ok(None);
        }

        array
            .map_parts(|part| part.take(indices.clone()))
            .map(|taken| Some(taken.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BitSplit;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn test_take_pushes_down_without_executing() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_iter([1.0f32, -2.5, 3.25, 4.5]);
        let encoded = BitSplit::split_float_exponent(&input, &mut ctx)?;
        let taken = encoded
            .into_array()
            .take(buffer![3u32, 0, 2].into_array())?
            .optimize_ctx(&SESSION)?;

        assert!(
            taken.is::<BitSplit>(),
            "expected take to push down into BitSplit, got {}",
            taken.encoding_id()
        );
        assert_arrays_eq!(
            taken,
            PrimitiveArray::from_iter([4.5f32, 1.0, 3.25]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_take_bit_split_conformance() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter([Some(10u32), None, Some(20), Some(30)]);
        let encoded = BitSplit::split_bytes(&input, &mut ctx)?;
        test_take_conformance(&encoded.into_array(), &mut ctx);
        Ok(())
    }
}
