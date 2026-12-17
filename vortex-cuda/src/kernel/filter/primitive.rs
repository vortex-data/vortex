// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::array::Canonical;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::dtype::NativePType;
use vortex::error::VortexResult;
use vortex::mask::Mask;

use crate::CudaExecutionCtx;
use crate::filter::FilterElement;
use crate::kernel::filter::filter_fixed_width;
use crate::kernel::filter::filter_validity;

/// Filters primitive values at their native width.
///
/// Applying the same mask to validity keeps nulls at their selected positions.
pub(super) async fn filter_primitive<T: NativePType + FilterElement>(
    array: PrimitiveArray,
    mask: Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let PrimitiveDataParts {
        buffer, validity, ..
    } = array.into_data_parts();

    let filtered_validity = filter_validity(validity, &mask, ctx).await?;
    let filtered_values = filter_fixed_width::<T>(buffer, mask, ctx).await?;

    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        filtered_values,
        T::PTYPE,
        filtered_validity,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::FilterArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::assert_arrays_eq;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::mask::Mask;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use crate::CanonicalCudaExt;
    use crate::FilterExecutor;
    use crate::executor::CudaExecute;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::i32_sparse(
        PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6, 7, 8]),
        Mask::from_iter([true, false, true, false, true, false, true, false])
    )]
    #[case::i32_dense(
        PrimitiveArray::from_iter([10i32, 20, 30, 40, 50]),
        Mask::from_iter([true, true, true, false, true])
    )]
    #[case::i64_large(
        PrimitiveArray::from_iter((0..1000i64).collect::<Vec<_>>()),
        Mask::from_iter((0..1000).map(|i| i % 3 == 0))
    )]
    #[case::f64_values(
        PrimitiveArray::from_iter([1.1f64, 2.2, 3.3, 4.4, 5.5]),
        Mask::from_iter([false, true, false, true, false])
    )]
    #[case::u8_all_true(
        PrimitiveArray::from_iter([1u8, 2, 3, 4, 5]),
        Mask::from_iter([true, true, true, true, true])
    )]
    #[case::u32_all_false(
        PrimitiveArray::from_iter([1u32, 2, 3, 4, 5]),
        Mask::from_iter([false, false, false, false, false])
    )]
    #[crate::test]
    async fn test_gpu_filter(
        #[case] input: PrimitiveArray,
        #[case] mask: Mask,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create CUDA execution context");

        let filter_array = FilterArray::try_new(input.clone().into_array(), mask.clone())?;

        let gpu_result = FilterExecutor
            .execute(filter_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU filter failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(filter_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_gpu_filter_large_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create CUDA execution context");

        // Create a large array to test multi-block execution
        let data: Vec<i32> = (0..2050).collect();
        let input = PrimitiveArray::from_iter(data);

        // Select every 7th element
        let mask = Mask::from_iter((0..2050).map(|i| i % 7 == 0));

        let filter_array = FilterArray::try_new(input.into_array(), mask)?;

        let gpu_result = FilterExecutor
            .execute(filter_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU filter failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_eq!(filter_array.len(), gpu_result.len());
        assert_arrays_eq!(filter_array, gpu_result, &mut ctx);

        Ok(())
    }
}
