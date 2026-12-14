// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::min_max::MinMax;
use vortex_aggregates::min_max::make_minmax_dtype;
use vortex_aggregates::min_max::min_max;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::scalar::Scalar;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;
use crate::ALPArraySlotsExt;
use crate::ALPFloat;
use crate::match_each_alp_float_ptype;

/// ALP-specific min/max kernel.
///
/// Decoding multiplies each encoded integer by positive powers of ten, which preserves order, so
/// the extrema of an array without patches are the decoded extrema of its encoded integers. Those
/// are often already cached as statistics of the encoded child. An array with patches holds fill
/// values at the patched positions, which may come from rows outside a slice, so it is decoded.
#[derive(Debug)]
pub(crate) struct ALPMinMaxKernel;

impl DynAggregateKernel for ALPMinMaxKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(options) = aggregate_fn.as_opt::<MinMax>() else {
            return Ok(None);
        };

        let Some(alp) = batch.as_opt::<ALP>() else {
            return Ok(None);
        };

        if alp.patches().is_some() {
            return Ok(None);
        }

        let struct_dtype = make_minmax_dtype(batch.dtype());
        let Some(encoded) = min_max(alp.encoded(), ctx, *options)? else {
            return Ok(Some(Scalar::null(struct_dtype)));
        };

        let exponents = alp.exponents();
        let (min, max) = match_each_alp_float_ptype!(batch.dtype().as_ptype(), |T| {
            let decode = |scalar: &Scalar| {
                let value: <T as ALPFloat>::ALPInt = scalar
                    .try_into()
                    .vortex_expect("ALP encoded extrema match the encoded integer type");
                Scalar::primitive(<T as ALPFloat>::decode_single(value, exponents), NonNullable)
            };
            (decode(&encoded.min), decode(&encoded.max))
        });

        Ok(Some(Scalar::struct_(struct_dtype, vec![min, max])))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_aggregates::min_max::min_max;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::alp_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        vortex_aggregates::initialize(&session);
        session
    });

    fn check(values: PrimitiveArray) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let alp = alp_encode(values.as_view(), None, &mut ctx)?.into_array();
        let expected = min_max(&values.into_array(), &mut ctx, NumericalAggregateOpts::default())?
            .map(|r| (r.min, r.max));
        let actual =
            min_max(&alp, &mut ctx, NumericalAggregateOpts::default())?.map(|r| (r.min, r.max));
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn without_patches() -> VortexResult<()> {
        check(PrimitiveArray::from_iter([1.25f64, -3.5, 0.0, 99.75, 12.5]))
    }

    #[test]
    fn with_nulls() -> VortexResult<()> {
        check(PrimitiveArray::from_option_iter([
            Some(2.5f32),
            None,
            Some(-0.125),
            None,
            Some(7.75),
        ]))
    }

    #[test]
    fn with_patches() -> VortexResult<()> {
        check(PrimitiveArray::from_iter([1.5f64, 2.25, 1e300, -0.5, std::f64::consts::PI]))
    }
}
