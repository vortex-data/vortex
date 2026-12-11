// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregate kernels for run-end encoded arrays.

pub(crate) mod is_constant;
pub(crate) mod is_sorted;
pub(crate) mod min_max;
pub(crate) mod sum;

use std::ops::Range;

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::runend::RunEnd;
use vortex_array::arrays::runend::RunEndArrayExt;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_error::VortexResult;

/// Returns the active physical run range covering `[offset..offset + len)` for a non-empty
/// [`RunEnd`] array.
pub(super) fn active_physical_range(
    run_end: ArrayView<'_, RunEnd>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Range<usize>> {
    debug_assert!(!run_end.is_empty());

    let ends = run_end.ends();
    let num_runs = ends.len();
    if num_runs == 1 {
        return Ok(0..1);
    }

    if run_end.offset() == 0 {
        let last_end = usize::try_from(&ends.execute_scalar(num_runs - 1, ctx)?)?;
        if last_end == run_end.len() {
            let first_end = usize::try_from(&ends.execute_scalar(0, ctx)?)?;
            if first_end > 0 {
                return Ok(0..num_runs);
            }
        }
    }

    run_end.find_physical_range(0..run_end.len(), ctx)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::RunEnd;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_constant::is_constant;

    pub(crate) static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn sliced_single_run_is_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = RunEnd::try_new(
            buffer![7_u64, 10].into_array(),
            buffer![2_u64, 3].into_array(),
            &mut ctx,
        )?;

        assert!(is_constant(&array.slice(2..5)?, &mut ctx)?);
        Ok(())
    }
}
